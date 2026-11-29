"""Offline unit & integration tests for Phase 2 FastAPI server and Watchdog sync."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from rag_agent.config import RagConfig
from rag_agent.ingestion import sync_paths
from rag_agent.providers.base import ChatResponse, ModelCapabilities, ModelInfo, StreamChunk
from rag_agent.server import ServerRuntime, create_app
from rag_agent.server.watcher import FolderWatcherManager
from rag_agent.workspaces import WorkspaceManager
from test_phase1 import FakeEmbedder, FakeProvider, FakeReranker


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_line = "{}"
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_line = line[5:].strip()
        events.append((ev_name, json.loads(data_line)))
    return events


class _RichFakeProvider(FakeProvider):
    """Fake provider that also emits thinking chunks for SSE verification."""

    def get_capabilities(self, model: str) -> ModelCapabilities:
        del model
        return ModelCapabilities(tools=self.tools_supported, thinking=True)

    def list_models(self, include_capabilities: bool = False) -> list[ModelInfo]:
        caps = self.get_capabilities("fake-model") if include_capabilities else None
        return [
            ModelInfo(
                name="fake-model",
                provider=self.name,
                size_bytes=2 * 1024**3,
                capabilities=caps,
            )
        ]

    def stream_chat(
        self,
        model: str,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        temperature: float = 0.15,
        num_ctx: int = 8192,
        think: bool = False,
    ):
        del model, messages, temperature, num_ctx
        if think:
            yield StreamChunk(kind="thinking", text="Checking retrieved facts. ")
        if tools and self.raise_tool_unsupported:
            self.tools_supported = False
            from rag_agent.providers.base import ToolUnsupportedError

            raise ToolUnsupportedError("tools not supported")
        text = "Payload max is 12 MB [spec.md, p.1]."
        for tok in text.split(" "):
            yield StreamChunk(kind="token", text=tok + " ")
        yield StreamChunk(kind="done")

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
        del model, messages, temperature, num_ctx, think
        if tools and self.raise_tool_unsupported:
            self.tools_supported = False
            from rag_agent.providers.base import ToolUnsupportedError

            raise ToolUnsupportedError("tools not supported")
        return ChatResponse(
            content="Payload max is 12 MB [spec.md, p.1].",
            thinking="Verified in spec.md.",
        )


class TestPhase2Api(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_env = {
            k: os.environ.get(k)
            for k in ("RAG_CONFIG_FILE", "RAG_INDEX_DIR", "RAG_LOGS_DIR")
        }
        os.environ["RAG_CONFIG_FILE"] = str(self.root / "LocalRAG" / "config.json")
        os.environ["RAG_INDEX_DIR"] = str(self.root / "index")
        os.environ["RAG_LOGS_DIR"] = str(self.root / "logs")

        self.provider = _RichFakeProvider(tools_supported=False)
        self.runtime = ServerRuntime(
            config_path=Path(os.environ["RAG_CONFIG_FILE"]),
            embedder_factory=lambda _cfg: FakeEmbedder(dim=4),
            reranker_factory=lambda _cfg: FakeReranker(),
            provider_factory=lambda _cfg: self.provider,
        )
        self.app = create_app(runtime=self.runtime, enable_watcher=False)

    def tearDown(self) -> None:
        for key, val in self.old_env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        self.tmp.cleanup()

    def test_health_hardware_models_and_settings(self) -> None:
        with TestClient(self.app) as client:
            r_health = client.get("/api/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json()["status"], "ok")

            r_hw = client.get("/api/hardware")
            self.assertEqual(r_hw.status_code, 200)
            hw = r_hw.json()
            self.assertIn("cpu", hw)
            self.assertIn("ram", hw)
            self.assertIn("guidance", hw)
            self.assertIn("recommended_num_ctx", hw["guidance"])

            r_models = client.get("/api/models")
            self.assertEqual(r_models.status_code, 200)
            self.assertEqual(r_models.json()["models"][0]["name"], "fake-model")

            r_test = client.post("/api/providers/test", json={})
            self.assertEqual(r_test.status_code, 200)
            self.assertTrue(r_test.json()["ok"])

            r_patch = client.patch("/api/settings", json={"temperature": 0.25, "think": False})
            self.assertEqual(r_patch.status_code, 200)
            self.assertEqual(r_patch.json()["effective"]["temperature"], 0.25)
            self.assertFalse(r_patch.json()["effective"]["think"])

            r_reset = client.post("/api/settings/reset")
            self.assertEqual(r_reset.status_code, 200)
            self.assertEqual(r_reset.json()["effective"]["temperature"], 0.15)

    def test_upload_search_chat_stream_eval_and_delete(self) -> None:
        with TestClient(self.app) as client:
            r_ws = client.post("/api/workspaces", json={"name": "manuals"})
            self.assertEqual(r_ws.status_code, 200)

            r_up = client.post(
                "/api/workspaces/manuals/upload",
                files=[
                    (
                        "files",
                        (
                            "spec.md",
                            b"# Gateway\nMaximum payload size is 12 MB per request.",
                            "text/markdown",
                        ),
                    )
                ],
            )
            self.assertEqual(r_up.status_code, 200)
            self.assertEqual(r_up.json()["sync"]["indexed"], 1)

            r_docs = client.get("/api/workspaces/manuals/documents")
            self.assertEqual(r_docs.status_code, 200)
            docs = r_docs.json()["documents"]
            self.assertEqual(len(docs), 1)
            doc_id = docs[0]["doc_id"]

            r_search = client.post(
                "/api/search",
                json={"query": "gateway payload 12 MB", "workspace": "manuals", "top_k": 3},
            )
            self.assertEqual(r_search.status_code, 200)
            s_data = r_search.json()
            self.assertGreaterEqual(len(s_data["hybrid"]), 1)
            self.assertEqual(s_data["reranked"][0]["filename"], "spec.md")

            r_chat = client.post(
                "/api/chat",
                json={"question": "What is max payload?", "workspace": "manuals"},
            )
            self.assertEqual(r_chat.status_code, 200)
            self.assertEqual(r_chat.json()["mode"], "direct")
            self.assertIn("12 MB", r_chat.json()["answer"])

            r_stream = client.post(
                "/api/chat/stream",
                json={"question": "What is max payload?", "workspace": "manuals", "think": True},
            )
            self.assertEqual(r_stream.status_code, 200)
            events = _parse_sse(r_stream.text)
            ev_types = [name for name, _ in events]
            self.assertEqual(ev_types[0], "mode")
            self.assertIn("status", ev_types)
            self.assertIn("thinking", ev_types)
            self.assertIn("token", ev_types)
            self.assertIn("sources", ev_types)
            self.assertEqual(ev_types[-1], "done")

            stages = [p.get("stage") for name, p in events if name == "status"]
            self.assertIn("searching", stages)
            self.assertIn("reranking", stages)

            r_eval = client.post(
                "/api/eval/run",
                json={
                    "workspace": "manuals",
                    "compare_baseline": True,
                    "questions": [
                        {
                            "id": "q1",
                            "question": "What is the gateway max payload?",
                            "expected_sources": ["spec.md"],
                            "expected_keywords": ["12 MB"],
                            "unanswerable": False,
                        }
                    ],
                },
            )
            self.assertEqual(r_eval.status_code, 200)
            self.assertEqual(r_eval.json()["retrieval"]["reranked_recall_at_5"], 1.0)
            self.assertEqual(r_eval.json()["qa"]["pass_rate"], 1.0)

            r_traces = client.get("/api/traces?limit=5")
            self.assertEqual(r_traces.status_code, 200)
            self.assertGreaterEqual(len(r_traces.json()["traces"]), 1)

            r_del = client.delete(
                f"/api/workspaces/manuals/documents/{doc_id}?delete_file=true"
            )
            self.assertEqual(r_del.status_code, 200)
            self.assertEqual(r_del.json()["remaining_chunks"], 0)

    def test_watchdog_auto_sync_on_create_and_delete(self) -> None:
        watch_dir = self.root / "watched"
        watch_dir.mkdir(parents=True, exist_ok=True)
        index_dir = self.root / "watch_index"
        embedder = FakeEmbedder(dim=4)
        cfg = RagConfig(
            index_dir=index_dir,
            logs_dir=self.root / "watch_logs",
            embed_model="nomic-embed-text:latest",
        )
        sync_done = threading.Event()
        sync_results: list[dict] = []

        def on_sync(workspace: str, folders: list[Path]) -> dict:
            store = WorkspaceManager(cfg.index_dir).open_store(workspace)
            try:
                res = sync_paths(folders, store, embedder, cfg, prune=True)
                payload = {"indexed": res.indexed, "deleted": res.deleted, "total": res.total_chunks}
                sync_results.append(payload)
                sync_done.set()
                return payload
            finally:
                store.close()

        watcher = FolderWatcherManager(sync_callback=on_sync, debounce_seconds=0.25)
        watcher.start({"default": [str(watch_dir)]})
        try:
            doc_path = watch_dir / "dropped.md"
            doc_path.write_text("# Watch\nWatchdog auto-indexed content.", encoding="utf-8")
            self.assertTrue(sync_done.wait(timeout=5.0), "Watcher did not sync new file")
            self.assertEqual(sync_results[-1]["total"], 1)

            sync_done.clear()
            doc_path.unlink()
            self.assertTrue(sync_done.wait(timeout=5.0), "Watcher did not sync deleted file")
            self.assertEqual(sync_results[-1]["deleted"], 1)
            self.assertEqual(sync_results[-1]["total"], 0)
        finally:
            watcher.stop()

    def test_hardware_kv_cache_auto_tuning_8gb_unlock(self) -> None:
        from unittest.mock import patch
        from rag_agent.server.hardware import inspect_hardware

        fake_gpu = [{"name": "NVIDIA GeForce RTX 5060 Laptop GPU", "vram_total_gb": 7.96, "vram_used_gb": 0.5, "vram_free_gb": 7.46}]
        with patch("rag_agent.server.hardware._query_nvidia_gpus", return_value=fake_gpu):
            # 1. Unconfigured -> capped at 8192 to avoid CUDA crash 0xc0000409
            hw_default = inspect_hardware(env={})
            self.assertEqual(hw_default["guidance"]["vram_tier"], "mid_vram_8gb")
            self.assertEqual(hw_default["guidance"]["recommended_num_ctx"], 8192)
            self.assertEqual(hw_default["guidance"]["safe_max_num_ctx"], 8192)
            self.assertFalse(hw_default["guidance"]["extended_context_unlocked"])
            self.assertFalse(hw_default["ollama_kv_cache"]["auto_tuned"])
            self.assertEqual(hw_default["ollama_kv_cache"]["status"], "not_configured")
            self.assertTrue(any("0xc0000409" in t for t in hw_default["guidance"]["tips"]))

            # 2. Partial env -> still capped at 8192
            hw_partial = inspect_hardware(env={"OLLAMA_FLASH_ATTENTION": "1"})
            self.assertEqual(hw_partial["ollama_kv_cache"]["status"], "partial")
            self.assertFalse(hw_partial["guidance"]["extended_context_unlocked"])
            self.assertEqual(hw_partial["guidance"]["safe_max_num_ctx"], 8192)

            # 3. Tuned env (Flash Attention + q8_0 KV cache) -> unlocks 16K-32K cleanly
            hw_tuned = inspect_hardware(
                env={"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}
            )
            self.assertEqual(hw_tuned["ollama_kv_cache"]["status"], "active")
            self.assertTrue(hw_tuned["ollama_kv_cache"]["auto_tuned"])
            self.assertTrue(hw_tuned["guidance"]["extended_context_unlocked"])
            self.assertEqual(hw_tuned["guidance"]["recommended_num_ctx"], 16384)
            self.assertEqual(hw_tuned["guidance"]["safe_max_num_ctx"], 32768)

            # 4. Also verify GET /api/hardware HTTP response with os.environ overrides
            with patch.dict(
                os.environ,
                {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"},
                clear=False,
            ):
                with TestClient(self.app) as client:
                    r_hw = client.get("/api/hardware")
                    self.assertEqual(r_hw.status_code, 200)
                    payload = r_hw.json()
                    self.assertTrue(payload["ollama_kv_cache"]["auto_tuned"])
                    self.assertTrue(payload["guidance"]["extended_context_unlocked"])
                    self.assertEqual(payload["guidance"]["safe_max_num_ctx"], 32768)

    def test_delta_indexing_per_page_sha256_and_watchdog_skip(self) -> None:
        import time
        import pymupdf

        class _CountingEmbedder:
            def __init__(self) -> None:
                self.inner = FakeEmbedder(dim=4)
                self.embed_calls: list[list[str]] = []

            def embed_documents(self, texts: list[str]):
                self.embed_calls.append(list(texts))
                return self.inner.embed_documents(texts)

            def embed_query(self, text: str):
                return self.inner.embed_query(text)

        def _make_pdf(path: Path, page_texts: list[str]) -> None:
            doc = pymupdf.open()
            for txt in page_texts:
                page = doc.new_page()
                page.insert_text((72, 72), txt)
            doc.save(path)
            doc.close()

        pdf_path = self.root / "manual.pdf"
        _make_pdf(
            pdf_path,
            [
                "Alpha retention SLA is 30 days.",
                "Initial rate limit is 100 requests per second.",
                "Omega backup window starts at 02:00 UTC.",
            ],
        )

        cfg = RagConfig(
            index_dir=self.root / "delta_idx",
            logs_dir=self.root / "delta_logs",
            embed_model="nomic-embed-text:latest",
        )
        embedder = _CountingEmbedder()
        store = WorkspaceManager(cfg.index_dir).open_store("default")
        try:
            res1 = sync_paths([pdf_path], store, embedder, cfg)
            self.assertEqual(res1.indexed, 1)
            self.assertEqual(res1.pages_indexed, 3)
            self.assertEqual(res1.pages_skipped, 0)
            self.assertEqual(sum(len(c) for c in embedder.embed_calls), 3)

            # Edit ONLY page 2 while keeping pages 1 and 3 identical
            embedder.embed_calls.clear()
            _make_pdf(
                pdf_path,
                [
                    "Alpha retention SLA is 30 days.",
                    "Updated rate limit is 250 requests per second.",
                    "Omega backup window starts at 02:00 UTC.",
                ],
            )
            res2 = sync_paths([pdf_path], store, embedder, cfg)
            self.assertEqual(res2.indexed, 1)
            self.assertEqual(res2.pages_indexed, 1)
            self.assertEqual(res2.pages_skipped, 2)
            # Only page 2's chunk should have been re-embedded
            self.assertEqual(sum(len(c) for c in embedder.embed_calls), 1)
            self.assertIn("250", embedder.embed_calls[0][0])

            # All 3 pages must remain searchable in vector + keyword index
            hits_p1 = store.dense_search(embedder.embed_query("Alpha retention SLA"), top_k=3)
            hits_p2 = store.dense_search(embedder.embed_query("250 requests"), top_k=3)
            hits_p3 = store.dense_search(embedder.embed_query("Omega backup"), top_k=3)
            self.assertTrue(any("30 days" in h["text"] for h in hits_p1))
            self.assertTrue(any("250 requests" in h["text"] for h in hits_p2))
            self.assertTrue(any("02:00 UTC" in h["text"] for h in hits_p3))
        finally:
            store.close()

        # Verify Watchdog SHA-256 pre-filter skips redundant unchanged events
        watch_dir = self.root / "delta_watch"
        watch_dir.mkdir(parents=True, exist_ok=True)
        note = watch_dir / "unchanged.md"
        note.write_text("# Note\nStatic content.", encoding="utf-8")

        callback_count = 0

        def _noop_sync(_ws: str, _folders: list[Path]) -> dict:
            nonlocal callback_count
            callback_count += 1
            return {"indexed": 1}

        watcher = FolderWatcherManager(sync_callback=_noop_sync, debounce_seconds=0.1)
        watcher.start({"default": [str(watch_dir)]})
        try:
            # Triggering modified event without content change must skip scheduling sync
            watcher._schedule_sync("default", "modified", str(note))
            time.sleep(0.25)
            st = watcher.status()
            self.assertEqual(st["skipped_events"], 1)
            self.assertEqual(callback_count, 0)
        finally:
            watcher.stop()

    def test_elastic_vram_guard_and_kv_provision_endpoint(self) -> None:
        from unittest.mock import patch
        from rag_agent.server.hardware import resolve_safe_num_ctx

        tight_gpu = {
            "gpus": [{"name": "RTX 5060", "vram_total_gb": 7.96, "vram_free_gb": 0.9}],
            "guidance": {"extended_context_unlocked": True, "safe_max_num_ctx": 32768},
        }
        ctx1, warn1 = resolve_safe_num_ctx(16384, hardware_info=tight_gpu)
        self.assertEqual(ctx1, 8192)
        self.assertIn("Stepped num_ctx down", warn1)

        critical_gpu = {
            "gpus": [{"name": "RTX 5060", "vram_total_gb": 7.96, "vram_free_gb": 0.45}],
            "guidance": {"extended_context_unlocked": True, "safe_max_num_ctx": 32768},
        }
        ctx2, warn2 = resolve_safe_num_ctx(8192, hardware_info=critical_gpu)
        self.assertEqual(ctx2, 4096)
        self.assertIn("4096", warn2)

        with TestClient(self.app) as client:
            r_bad = client.post("/api/hardware/enable-kv-cache", json={"kv_cache_type": "invalid"})
            self.assertEqual(r_bad.status_code, 400)

            with patch(
                "rag_agent.server.app.provision_ollama_kv_cache",
                return_value={
                    "ok": True,
                    "kv_cache_type": "q8_0",
                    "flash_attention": "1",
                    "persisted_registry": True,
                    "restart_required": True,
                    "hardware": {"ollama_kv_cache": {"auto_tuned": True}},
                },
            ):
                r_ok = client.post("/api/hardware/enable-kv-cache", json={"kv_cache_type": "q8_0"})
                self.assertEqual(r_ok.status_code, 200)
                self.assertTrue(r_ok.json()["ok"])


if __name__ == "__main__":
    unittest.main()
