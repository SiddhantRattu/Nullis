"""Offline unit tests for Phase 1 engine refactoring."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path

import httpx
import numpy as np

from rag_agent.agent import RagAgent
from rag_agent.config import RagConfig
from rag_agent.ingestion import sync_paths
from rag_agent.providers.base import (
    ChatResponse,
    LLMProvider,
    ModelCapabilities,
    ModelInfo,
    StreamChunk,
    ToolCall,
    ToolUnsupportedError,
)
from rag_agent.providers.openai_compat import OpenAICompatibleProvider
from rag_agent.settings import (
    load_user_settings,
    reset_user_settings,
    set_user_setting,
)
from rag_agent.store import EmbeddingMismatchError, HybridStore
from rag_agent.workspaces import WorkspaceManager, normalize_workspace_name


class FakeEmbedder:
    """Deterministic lightweight embedder for offline tests."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for idx, ch in enumerate(text.encode("utf-8")):
            v[idx % self.dim] += float((ch % 31) + 1)
        norm = float(np.linalg.norm(v))
        return v / (norm if norm > 0 else 1.0)

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        del batch_size
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._vec(query)


class FakeReranker:
    """Deterministic reranker that boosts chunks matching query words."""

    def rerank(
        self, query: str, candidates: list[dict], top_k: int | None = None
    ) -> list[dict]:
        q_words = set(query.lower().split())
        scored = []
        for c in candidates:
            item = dict(c)
            c_words = set(c["contextual_text"].lower().split())
            overlap = len(q_words & c_words)
            score = min(0.99, 0.2 + 0.2 * overlap)
            item["raw_rerank_score"] = score
            item["rerank_score"] = score
            scored.append(item)
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[: (top_k or 5)]


class FakeProvider(LLMProvider):
    """Configurable mock LLMProvider for testing agentic and direct modes."""

    name = "fake"

    def __init__(
        self,
        *,
        tools_supported: bool = True,
        raise_tool_unsupported: bool = False,
    ) -> None:
        self.tools_supported = tools_supported
        self.raise_tool_unsupported = raise_tool_unsupported
        self.calls: list[dict] = []

    def list_models(self, include_capabilities: bool = False) -> list[ModelInfo]:
        caps = self.get_capabilities("fake-model") if include_capabilities else None
        return [ModelInfo(name="fake-model", provider=self.name, capabilities=caps)]

    def get_capabilities(self, model: str) -> ModelCapabilities:
        del model
        return ModelCapabilities(tools=self.tools_supported, thinking=False)

    def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        temperature: float = 0.15,
        num_ctx: int = 8192,
        think: bool = False,
    ) -> ChatResponse:
        del model, temperature, num_ctx, think
        self.calls.append({"messages": messages, "tools": tools})
        if tools and self.raise_tool_unsupported:
            self.tools_supported = False
            raise ToolUnsupportedError("tools not supported by model")
        if tools:
            return ChatResponse(content="Agent answer [doc.md, p.1]")
        return ChatResponse(content="Direct answer [doc.md, p.1]")

    def stream_chat(
        self,
        model: str,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        temperature: float = 0.15,
        num_ctx: int = 8192,
        think: bool = False,
    ) -> Iterator[StreamChunk]:
        del model, temperature, num_ctx, think
        if tools and self.raise_tool_unsupported:
            self.tools_supported = False
            raise ToolUnsupportedError("tools not supported by model")
        text = "Agent streamed" if tools else "Direct streamed"
        for tok in text.split(" "):
            yield StreamChunk(kind="token", text=tok + " ")
        yield StreamChunk(kind="done")


class TestSettingsAndConfig(unittest.TestCase):
    def test_settings_persistence_and_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "LocalRAG" / "config.json"
            saved, val = set_user_setting("num_ctx", "12288", path=cfg_file)
            self.assertEqual(saved, cfg_file)
            self.assertEqual(val, 12288)
            set_user_setting("think", "false", path=cfg_file)
            set_user_setting("rag_mode", "direct", path=cfg_file)

            loaded = load_user_settings(cfg_file)
            self.assertEqual(loaded["num_ctx"], 12288)
            self.assertIs(loaded["think"], False)
            self.assertEqual(loaded["rag_mode"], "direct")

            with self.assertRaises(KeyError):
                set_user_setting("nonexistent_key", "123", path=cfg_file)

            old_env = os.environ.get("RAG_NUM_CTX")
            try:
                os.environ["RAG_NUM_CTX"] = "16384"
                cfg = RagConfig.load(config_path=cfg_file, llm_model="phi4-mini:latest")
                # env beats config.json, override beats defaults
                self.assertEqual(cfg.num_ctx, 16384)
                self.assertIs(cfg.think, False)
                self.assertEqual(cfg.llm_model, "phi4-mini:latest")

                cfg_override = RagConfig.load(config_path=cfg_file, num_ctx=4096)
                # explicit override beats env
                self.assertEqual(cfg_override.num_ctx, 4096)
            finally:
                if old_env is None:
                    os.environ.pop("RAG_NUM_CTX", None)
                else:
                    os.environ["RAG_NUM_CTX"] = old_env

            reset_user_settings(cfg_file)
            self.assertFalse(cfg_file.exists())


class TestWorkspacesAndSync(unittest.TestCase):
    def test_legacy_migration_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = Path(tmp) / "index"
            legacy_store = HybridStore(index_dir)
            legacy_store.set_meta("embed_model", "nomic-embed-text:latest")
            legacy_store.close()

            mgr = WorkspaceManager(index_dir)
            workspaces = mgr.list_workspaces()
            names = [w["name"] for w in workspaces]
            self.assertIn("default", names)
            self.assertFalse((index_dir / "store.db").exists())
            self.assertTrue((index_dir / "default" / "store.db").exists())

            mgr.create_workspace("Papers")
            self.assertEqual(normalize_workspace_name("Papers"), "papers")
            papers_store = mgr.open_store("papers")
            self.assertEqual(papers_store.total_chunks(), 0)
            papers_store.close()

    def test_sync_pruning_compaction_and_embed_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs_dir = root / "docs"
            docs_dir.mkdir()
            file_a = docs_dir / "alpha.md"
            file_b = docs_dir / "beta.md"
            file_c = docs_dir / "gamma.md"
            file_a.write_text("# Alpha\nAlpha server limit is 100 MB.", encoding="utf-8")
            file_b.write_text("# Beta\nBeta timeout is 45 seconds.", encoding="utf-8")
            file_c.write_text("# Gamma\nGamma cache limit is 512 MB.", encoding="utf-8")

            cfg = RagConfig(
                index_dir=root / "index",
                logs_dir=root / "logs",
                embed_model="nomic-embed-text:latest",
            )
            mgr = WorkspaceManager(cfg.index_dir)
            store = mgr.open_store("default")
            try:
                embedder = FakeEmbedder(dim=4)

                res1 = sync_paths([docs_dir], store, embedder, cfg, prune=True)
                self.assertEqual(res1.indexed, 3)
                self.assertEqual(res1.deleted, 0)
                self.assertEqual(store.total_chunks(), 3)

                # Second sync skips unchanged
                res2 = sync_paths([docs_dir], store, embedder, cfg, prune=True)
                self.assertEqual(res2.indexed, 0)
                self.assertEqual(res2.skipped, 3)

                # Embedding mismatch raises unless force=True
                cfg_other_embed = RagConfig(
                    index_dir=cfg.index_dir,
                    logs_dir=cfg.logs_dir,
                    embed_model="mxbai-embed-large:latest",
                )
                with self.assertRaises(EmbeddingMismatchError):
                    sync_paths([docs_dir], store, embedder, cfg_other_embed, prune=True)

                # Delete alpha.md and sync with prune=True -> compacts beta/gamma cleanly
                file_a.unlink()
                res3 = sync_paths([docs_dir], store, embedder, cfg, prune=True)
                self.assertEqual(res3.deleted, 1)
                self.assertEqual(store.total_chunks(), 2)

                emb = store._load_embeddings()
                self.assertEqual(emb.shape, (2, 4))
                dense_hits = store.dense_search(embedder.embed_query("Beta timeout"), top_k=5)
                self.assertEqual(len(dense_hits), 2)
                self.assertEqual({h["filename"] for h in dense_hits}, {"beta.md", "gamma.md"})
                if store.vector_backend == "numpy":
                    self.assertEqual({h["row_idx"] for h in dense_hits}, {0, 1})

                bm25_hits = store.bm25_search("Beta timeout", top_k=5)
                self.assertGreaterEqual(len(bm25_hits), 1)
                self.assertEqual(bm25_hits[0]["filename"], "beta.md")

                # Force rebuild with new embedding model succeeds
                res4 = sync_paths(
                    [docs_dir], store, FakeEmbedder(dim=6), cfg_other_embed, force=True, prune=True
                )
                self.assertEqual(res4.indexed, 2)
                self.assertEqual(store.get_embed_info(), ("mxbai-embed-large:latest", 6))
            finally:
                store.close()


class TestProvidersAndAgentFallback(unittest.TestCase):
    def test_openai_compatible_provider_json_and_sse(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "local-qwen"}, {"id": "local-llama"}]},
                )
            body = json.loads(request.content.decode("utf-8"))
            if body.get("tools") and body.get("model") == "no-tools-model":
                return httpx.Response(
                    400, json={"error": {"message": "tools are not supported"}}
                )
            if body.get("stream"):
                sse = (
                    'data: {"choices":[{"delta":{"reasoning_content":"think "}}]}\n\n'
                    'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n'
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"search_documents","arguments":"{\\"query\\":"}}]}}]}\n\n'
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"spec\\"}"}}]}}]}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    content=sse.encode("utf-8"),
                    headers={"Content-Type": "text/event-stream"},
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "hi",
                                "tool_calls": [
                                    {
                                        "id": "c0",
                                        "type": "function",
                                        "function": {
                                            "name": "list_documents",
                                            "arguments": "{}",
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )

        provider = OpenAICompatibleProvider(
            base_url="http://127.0.0.1:1234",
            transport=httpx.MockTransport(handler),
        )
        models = provider.list_models()
        self.assertEqual([m.name for m in models], ["local-qwen", "local-llama"])

        resp = provider.chat("local-qwen", [{"role": "user", "content": "hi"}], tools=[{"x": 1}])
        self.assertEqual(resp.content, "hi")
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0].name, "list_documents")

        with self.assertRaises(ToolUnsupportedError):
            provider.chat("no-tools-model", [{"role": "user", "content": "hi"}], tools=[{"x": 1}])
        self.assertFalse(provider.get_capabilities("no-tools-model").tools)

        chunks = list(
            provider.stream_chat("local-qwen", [{"role": "user", "content": "hi"}], tools=[{"x": 1}])
        )
        self.assertEqual([c.kind for c in chunks], ["thinking", "token", "tool_call", "done"])
        self.assertEqual(chunks[2].tool_call.arguments, {"query": "spec"})

    def test_agent_automatic_direct_fallback_and_stream(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs_dir = root / "docs"
            docs_dir.mkdir()
            (docs_dir / "doc.md").write_text(
                "# Spec\nGateway payload max is 12 MB.", encoding="utf-8"
            )
            cfg = RagConfig(
                index_dir=root / "index",
                logs_dir=root / "logs",
                rag_mode="auto",
                llm_model="fake-model",
                embed_model="nomic-embed-text:latest",
            )
            store = WorkspaceManager(cfg.index_dir).open_store("default")
            embedder = FakeEmbedder(dim=4)
            sync_paths([docs_dir], store, embedder, cfg)

            # Case 1: tools_supported=False -> resolves directly to "direct"
            provider_no_tools = FakeProvider(tools_supported=False)
            agent1 = RagAgent(cfg, store, embedder, FakeReranker(), provider_no_tools)
            res1 = agent1.ask("What is payload max?", log_trace=False)
            self.assertEqual(res1.mode, "direct")
            self.assertEqual(len(res1.retrieved_chunks), 1)
            self.assertIn("Direct answer", res1.answer)

            # Case 2: tools_supported=True but raises ToolUnsupportedError -> falls back
            provider_runtime_reject = FakeProvider(
                tools_supported=True, raise_tool_unsupported=True
            )
            agent2 = RagAgent(cfg, store, embedder, FakeReranker(), provider_runtime_reject)
            res2 = agent2.ask("What is payload max?", log_trace=False)
            self.assertEqual(res2.mode, "direct")
            self.assertFalse(provider_runtime_reject.get_capabilities("fake-model").tools)

            # Case 3: ask_stream events in direct mode
            events = list(agent2.ask_stream("What is payload max?", log_trace=False))
            types = [e["type"] for e in events]
            self.assertEqual(types[0], "mode")
            self.assertEqual(events[0]["mode"], "direct")
            self.assertIn("token", types)
            self.assertEqual(types[-1], "done")
            store.close()


if __name__ == "__main__":
    unittest.main()
