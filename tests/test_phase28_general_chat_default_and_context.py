"""Phase 28 tests: General Chat UI default, natural prompt/intent routing, ONNX web rerank, local-file bridge & memory."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.agent import (  # noqa: E402
    GENERAL_SYSTEM_PROMPT,
    RagAgent,
    _build_thread_context_brief,
    _contextualize_followup_query,
    _strip_ungrounded_urls,
    classify_general_intent,
    references_local_files,
    should_prefetch_web,
)
from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.ingestion import sync_paths  # noqa: E402
from rag_agent.memory import MemoryStore, extract_durable_user_memories  # noqa: E402
from rag_agent.providers.base import ChatResponse, ModelCapabilities, StreamChunk  # noqa: E402
from rag_agent.research import ResearchPlan, run_research_stream  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from test_phase9 import FakeEmbedder, FakeReranker  # noqa: E402


class _CapturingGeneralProvider:
    name = "fake-phase28"

    def __init__(self, reply: str = "Here is a direct answer.") -> None:
        self.reply = reply
        self.chat_calls: list[dict] = []
        self.stream_calls: list[dict] = []

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        self.chat_calls.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
        return ChatResponse(content=self.reply, thinking="")

    def stream_chat(self, model: str, messages: list[dict], **kwargs):
        self.stream_calls.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
        yield StreamChunk(kind="token", text=self.reply)


class _KeywordReranker:
    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        out = []
        for cand in candidates:
            txt = str(cand.get("contextual_text") or "").lower()
            score = 0.93 if "verified_winner" in txt else 0.41
            item = dict(cand)
            item["rerank_score"] = score
            out.append(item)
        out.sort(key=lambda x: x["rerank_score"], reverse=True)
        return out[:top_k]


class Phase28GeneralChatDefaultAndContextTests(unittest.TestCase):
    def test_ui_general_chat_default_and_persistence(self) -> None:
        reg_js = (ROOT / "src" / "rag_agent" / "ui" / "core" / "registry.js").read_text(encoding="utf-8")
        chat_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "chat.js").read_text(encoding="utf-8")

        self.assertIn('assistantMode: "general"', reg_js)
        self.assertIn('emptyWelcomeHtml(mode = "general")', chat_js)
        self.assertIn("nullis.assistantMode", chat_js)
        self.assertIn("Ask My Files", chat_js)
        for mode_attr in (
            'data-assistant-mode="general"',
            'data-assistant-mode="rag"',
            'data-assistant-mode="analyst"',
            'data-assistant-mode="research"',
        ):
            self.assertIn(mode_attr, chat_js)
        self.assertLess(
            chat_js.index('data-assistant-mode="general"'),
            chat_js.index('data-assistant-mode="rag"'),
        )
        self.assertIn('let _leftRailTab = "chats";', chat_js)
        self.assertIn('class="left-rail-tab active" data-left-tab="chats"', chat_js)
        self.assertLess(
            chat_js.index('data-left-tab="chats"'),
            chat_js.index('data-left-tab="files"'),
        )
        self.assertIn('class="left-rail-panel" id="left-panel-chats"', chat_js)
        self.assertIn('class="left-rail-panel hidden" id="left-panel-files"', chat_js)

    def test_prompt_quality_and_intent_temperature_routing(self) -> None:
        low_prompt = GENERAL_SYSTEM_PROMPT.lower()
        self.assertNotIn("fabricate", low_prompt)
        for internal_tok in ("run_python_calc", "query_table", "save_user_memory", "`web_search`"):
            self.assertNotIn(internal_tok, GENERAL_SYSTEM_PROMPT)
        self.assertIn("Do not use emojis", GENERAL_SYSTEM_PROMPT)
        self.assertIn("Based on live web search", GENERAL_SYSTEM_PROMPT)

        self.assertEqual(classify_general_intent("What are your limitations?")[0], "meta")
        self.assertEqual(classify_general_intent("Debug this Python traceback")[0], "coding")
        self.assertEqual(classify_general_intent("Draft a crisp partner outreach email")[0], "writing")
        self.assertEqual(classify_general_intent("Compare Ollama vs vLLM trade-offs")[0], "analysis")
        self.assertEqual(
            classify_general_intent("Summarize this attached PDF", has_attachments=True)[0],
            "attached_file",
        )
        self.assertNotEqual(
            classify_general_intent("Summarize my contract PDF")[0],
            "local_docs",
        )
        self.assertEqual(classify_general_intent("Explain recursion simply")[0], "explain")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            store = HybridStore(idx_dir / "default.db")
            try:
                cfg = RagConfig(
                    config_file=root / "config.json",
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    temperature=0.15,
                    enable_web_search=False,
                )
                provider = _CapturingGeneralProvider()
                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), provider)

                agent.ask("Draft a short launch announcement email", assistant_mode="general", log_trace=False)
                self.assertAlmostEqual(provider.chat_calls[-1]["kwargs"]["temperature"], 0.55, places=2)

                agent.ask("Fix this Python regex bug", assistant_mode="general", log_trace=False)
                self.assertAlmostEqual(provider.chat_calls[-1]["kwargs"]["temperature"], 0.1, places=2)

                sys_meta = agent._system_prompt(assistant_mode="general", question="What are your limitations?")
                self.assertIn("Turn style (meta):", sys_meta)
                self.assertIn("Current date:", sys_meta)
                self.assertNotIn("fabricate", sys_meta.lower())
                self.assertNotIn("`web_search`", sys_meta)

                # User custom temperature override is respected
                cfg_custom = RagConfig(
                    config_file=root / "config.json",
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    temperature=0.77,
                )
                agent_custom = RagAgent(cfg_custom, store, FakeEmbedder(), FakeReranker(), provider)
                self.assertAlmostEqual(agent_custom._effective_temperature("general", "coding"), 0.77, places=2)
            finally:
                store.close()

    def test_general_prefetch_web_reranking_and_freshness_dates(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            store = HybridStore(idx_dir / "default.db")
            try:
                cfg = RagConfig(
                    config_file=root / "config.json",
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    enable_web_search=True,
                )
                agent = RagAgent(cfg, store, FakeEmbedder(), _KeywordReranker(), _CapturingGeneralProvider())
                mock_hits = [
                    {
                        "title": "Old Low Signal",
                        "url": "https://example.org/old",
                        "domain": "example.org",
                        "snippet": "Outdated note",
                        "published_at": "2020-01-10",
                        "skip_enrich": "1",
                    },
                    {
                        "title": "Fresh Verified Guide",
                        "url": "https://example.org/new",
                        "domain": "example.org",
                        "snippet": "verified_winner specs and pricing",
                        "published_at": "2026-12-01",
                        "skip_enrich": "1",
                    },
                ]
                with patch("rag_agent.agent.search_web", return_value=mock_hits):
                    hits, ctx_text, step = agent._prefetch_web_context(
                        "latest GPU benchmark 2026", force=True
                    )
                self.assertIsNotNone(step)
                self.assertEqual(hits[0]["url"], "https://example.org/new")
                self.assertAlmostEqual(hits[0]["rerank_score"], 0.93, places=2)
                self.assertIn("Published: 2026-12-01", ctx_text)
            finally:
                store.close()

    def test_general_chat_ignores_workspace_files_and_reads_attachments_only(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            store = HybridStore(idx_dir / "default.db")
            try:
                cfg = RagConfig(
                    config_file=root / "config.json",
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    enable_web_search=True,
                )
                doc = root / "contract.md"
                doc.write_text(
                    "# Master Service Agreement\n\nVendor ACME Corp owes $4,500 due on 2026-12-31.",
                    encoding="utf-8",
                )
                csv_doc = root / "Final_Dataset_Complete.csv"
                csv_doc.write_text("item,value\nalpha,10\n", encoding="utf-8")
                sync_paths([doc, csv_doc], store, FakeEmbedder(), cfg)

                provider = _CapturingGeneralProvider("Here is what I can help with.")
                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), provider)

                # Workspace files must NEVER leak into General Chat system prompts
                aware_prompt = agent._system_prompt(assistant_mode="general", question="what can you do for me?")
                self.assertNotIn("Final_Dataset_Complete.csv", aware_prompt)
                self.assertNotIn("contract.md", aware_prompt)
                self.assertNotIn("Workspace files available", aware_prompt)
                self.assertNotIn("ACME Corp", aware_prompt)

                # Asking about contract/workspace files in General Chat must NOT retrieve workspace chunks
                with patch("rag_agent.agent.search_web") as mock_search:
                    res = agent.ask(
                        "Summarize my contract payment due date and amount",
                        assistant_mode="general",
                        force_web_search=False,
                        log_trace=False,
                    )
                    stream_events = list(
                        agent.ask_stream(
                            "Summarize my contract payment due date and amount",
                            assistant_mode="general",
                            force_web_search=False,
                            log_trace=False,
                        )
                    )
                mock_search.assert_not_called()
                self.assertEqual(res.retrieved_chunks, [])
                self.assertNotIn("ACME Corp", provider.chat_calls[0]["messages"][-1]["content"])
                done_stream = next(e["result"] for e in stream_events if e["type"] == "done")
                self.assertEqual(done_stream.retrieved_chunks, [])

                # Explicit message attachments DO work in General Chat and stay CaMeL-isolated from web search
                att_provider = _CapturingGeneralProvider("Project Orion budget is $9,200.")
                att_agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), att_provider)
                with patch("rag_agent.agent.search_web") as mock_search_att:
                    att_res = att_agent.ask(
                        "What is the budget in this attached file?",
                        assistant_mode="general",
                        attachment_context="[Attached file: notes.txt]\nProject Orion budget is $9,200.",
                        force_web_search=True,
                        log_trace=False,
                    )
                    att_stream = list(
                        att_agent.ask_stream(
                            "What is the budget in this attached file?",
                            assistant_mode="general",
                            attachment_context="[Attached file: notes.txt]\nProject Orion budget is $9,200.",
                            force_web_search=True,
                            log_trace=False,
                        )
                    )
                mock_search_att.assert_not_called()
                self.assertEqual(att_res.web_sources, [])
                self.assertIn("notes.txt", att_provider.chat_calls[0]["messages"][-1]["content"])
                self.assertEqual(att_provider.chat_calls[0]["kwargs"].get("temperature"), 0.15)
                done_att = next(e["result"] for e in att_stream if e["type"] == "done")
                self.assertEqual(done_att.web_sources, [])
                self.assertEqual(att_provider.stream_calls[0]["kwargs"].get("temperature"), 0.15)
            finally:
                store.close()

    def test_multiturn_anchor_and_thread_context_brief(self) -> None:
        hist = [
            {"role": "user", "content": "Compare NVIDIA RTX 5070 Ti specs"},
            {"role": "assistant", "content": "It has 16 GB GDDR7."},
            {"role": "user", "content": "How much VRAM?"},
            {"role": "assistant", "content": "16 GB."},
        ]
        resolved = _contextualize_followup_query("What about price?", hist)
        self.assertIn("NVIDIA RTX 5070 Ti", resolved)
        self.assertNotIn("How much VRAM", resolved)

        long_hist = [
            {"role": "user", "content": "Plan my local AI rollout for a Prague office"},
            {"role": "assistant", "content": "Sure."},
            {"role": "user", "content": "Keep hardware budget under $3000 on Windows"},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "Prefer concise bullet summaries"},
            {"role": "assistant", "content": "Okay."},
            {"role": "user", "content": "Which GPU fits best?"},
        ]
        brief = _build_thread_context_brief(long_hist)
        self.assertIn("[Active Thread Context]", brief)
        self.assertIn("Prague office", brief)
        self.assertIn("Windows", brief)

    def test_auto_memory_capture_and_taint_safety(self) -> None:
        mems = extract_durable_user_memories(
            "I live in Prague. I'm a Python developer. Please always answer concisely."
        )
        cats = {(c, k): txt for c, k, txt in mems}
        self.assertIn(("profile", "location"), cats)
        self.assertIn(("profile", "role"), cats)
        self.assertIn(("preferences", "style"), cats)

        # Questions & hypotheticals ignored
        self.assertEqual(extract_durable_user_memories("Do I live in Prague?"), [])
        self.assertEqual(extract_durable_user_memories("If I live in Berlin, what happens?"), [])

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            store = HybridStore(idx_dir / "default.db")
            mem_store = MemoryStore(idx_dir / "memory.db")
            try:
                cfg = RagConfig(
                    config_file=root / "config.json",
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    enable_web_search=False,
                )
                agent = RagAgent(
                    cfg,
                    store,
                    FakeEmbedder(),
                    FakeReranker(),
                    _CapturingGeneralProvider(),
                    memory_store=mem_store,
                )
                agent.ask(
                    "I live in Prague and I prefer concise bulleted answers.",
                    assistant_mode="general",
                    log_trace=False,
                )
                saved = mem_store.list_memories()
                self.assertGreaterEqual(len(saved), 2)
                self.assertIn("Prague", agent._system_prompt(assistant_mode="general"))

                # Tainted attachment turn must NOT auto-capture memory
                before_count = len(saved)
                agent.ask(
                    "I live in SecretCityForTest",
                    assistant_mode="general",
                    attachment_context="SENSITIVE_FILE_CONTENT",
                    log_trace=False,
                )
                after_txt = " ".join(m["content"] for m in mem_store.list_memories())
                self.assertEqual(len(mem_store.list_memories()), before_count)
                self.assertNotIn("SecretCityForTest", after_txt)
            finally:
                mem_store.close()
                store.close()

    def test_greeting_meta_web_guard_and_tool_gating(self) -> None:
        self.assertEqual(classify_general_intent("hi")[0], "greeting")
        self.assertEqual(classify_general_intent("hello there!")[0], "greeting")
        self.assertEqual(classify_general_intent("thanks!")[0], "greeting")
        self.assertEqual(classify_general_intent("what can you do for me")[0], "meta")
        self.assertEqual(classify_general_intent("will you sercfh web i enable it?")[0], "meta")

        for non_web_q in (
            "hi",
            "hello!",
            "thanks",
            "what can you do for me",
            "will you search web if i enable it?",
            "draft a polite thank-you email to my team",
        ):
            self.assertFalse(should_prefetch_web(non_web_q, force=True), f"Unexpected web prefetch for: {non_web_q}")

        self.assertTrue(should_prefetch_web("latest GPU benchmark 2026", force=True))
        self.assertTrue(should_prefetch_web("Search Amazon ergonomic mouse specs", force=True))

        class _ToolsCapableProvider(_CapturingGeneralProvider):
            def get_capabilities(self, model: str) -> ModelCapabilities:
                return ModelCapabilities(tools=True, thinking=False, vision=False, context_length=8192)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            store = HybridStore(idx_dir / "default.db")
            try:
                cfg = RagConfig(
                    config_file=root / "config.json",
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    enable_web_search=True,
                )
                prov = _ToolsCapableProvider()
                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), prov)

                with patch("rag_agent.agent.search_web") as mock_search:
                    res_hi = agent.ask("hi", assistant_mode="general", force_web_search=True, log_trace=False)
                    res_meta = agent.ask(
                        "what can you do for me",
                        assistant_mode="general",
                        force_web_search=True,
                        log_trace=False,
                    )
                mock_search.assert_not_called()
                self.assertEqual(res_hi.web_sources, [])
                self.assertEqual(res_meta.web_sources, [])
                # Greetings and meta capability turns omit tool schemas to stop raw tool-spec dumps
                self.assertIsNone(prov.chat_calls[0]["kwargs"].get("tools"))
                self.assertIsNone(prov.chat_calls[1]["kwargs"].get("tools"))

                # Streaming also skips web prefetch & omits tools for greetings
                with patch("rag_agent.agent.search_web") as mock_search_stream:
                    stream_hi = list(
                        agent.ask_stream("hi", assistant_mode="general", force_web_search=True, log_trace=False)
                    )
                mock_search_stream.assert_not_called()
                self.assertIsNone(prov.stream_calls[-1]["kwargs"].get("tools"))
                done_hi = next(e["result"] for e in stream_hi if e["type"] == "done")
                self.assertEqual(done_hi.web_sources, [])

                # Offline mode explicitly clarifies Web toggle CAN be enabled
                cfg_off = RagConfig(
                    config_file=root / "config.json",
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    enable_web_search=False,
                )
                agent_off = RagAgent(cfg_off, store, FakeEmbedder(), FakeReranker(), prov)
                sys_off = agent_off._system_prompt(
                    assistant_mode="general", question="will you sercfh web i enable it?"
                )
                self.assertIn("YES—you CAN search the live web", sys_off)
                self.assertIn("Turn style (meta):", sys_off)
            finally:
                store.close()

    def test_option_a_community_extract_cap_and_pro_bypass(self) -> None:
        from fastapi.testclient import TestClient
        from rag_agent.extractor import batch_extract
        from rag_agent.providers.base import ChatResponse, ModelCapabilities
        from rag_agent.server import ServerRuntime, create_app
        from rag_agent.workspaces import WorkspaceManager

        class _ExtractJsonProvider:
            name = "fake-extract-p28"

            def get_capabilities(self, model: str) -> ModelCapabilities:
                return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

            def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
                return ChatResponse(content='{"_rationale": "Found", "topic": "Spec", "_pages": [1]}')

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            logs_dir = root / "logs"
            docs_dir = root / "docs"
            docs_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(1, 5):
                (docs_dir / f"doc{idx}.md").write_text(f"# Doc {idx}\nTopic Spec {idx}", encoding="utf-8")

            cfg = RagConfig(config_file=cfg_file, index_dir=idx_dir, logs_dir=logs_dir)
            store = WorkspaceManager(idx_dir).open_store("default")
            try:
                sync_paths([docs_dir], store, FakeEmbedder(), cfg)
                capped = batch_extract(
                    store=store,
                    embedder=FakeEmbedder(),
                    reranker=FakeReranker(),
                    provider=_ExtractJsonProvider(),
                    config=cfg,
                    fields=["topic"],
                    max_docs=3,
                )
                self.assertEqual(capped["total_docs"], 4)
                self.assertEqual(capped["extracted_docs"], 3)
                self.assertTrue(capped["community_limit_applied"])
                self.assertEqual(capped["max_docs_limit"], 3)

                full = batch_extract(
                    store=store,
                    embedder=FakeEmbedder(),
                    reranker=FakeReranker(),
                    provider=_ExtractJsonProvider(),
                    config=cfg,
                    fields=["topic"],
                    max_docs=None,
                )
                self.assertEqual(full["total_docs"], 4)
                self.assertEqual(full["extracted_docs"], 4)
                self.assertFalse(full["community_limit_applied"])
            finally:
                store.close()

            rt = ServerRuntime(
                config_path=cfg_file,
                embedder_factory=lambda _c: FakeEmbedder(),
                reranker_factory=lambda _c: FakeReranker(),
                provider_factory=lambda _c: _ExtractJsonProvider(),
            )
            app = create_app(runtime=rt, enable_watcher=False)
            with patch.dict(
                "os.environ",
                {"RAG_CONFIG_FILE": str(cfg_file), "RAG_INDEX_DIR": str(idx_dir), "RAG_LOGS_DIR": str(logs_dir)},
                clear=False,
            ):
                with TestClient(app) as client:
                    resp = client.post(
                        "/api/extract",
                        json={"workspace": "default", "fields": ["topic"]},
                    )
                    self.assertEqual(resp.status_code, 200, resp.text)
                    payload = resp.json()
                    self.assertEqual(payload["total_docs"], 4)
                    self.assertEqual(payload["extracted_docs"], 4)
                    self.assertFalse(payload["community_limit_applied"])
                    self.assertIsNone(payload["max_docs_limit"])

    def test_ollama_xml_tool_parse_error_retry_and_fallback(self) -> None:
        import ollama
        from rag_agent.providers.base import ChatResponse, ModelCapabilities, StreamChunk, ToolCallParseError
        from rag_agent.providers.ollama_provider import OllamaProvider
        from rag_agent.workspaces import WorkspaceManager

        # 1) OllamaProvider raises ToolCallParseError (and preserves caps.tools=True) on XML parse errors
        prov = OllamaProvider()
        prov._cap_cache["qwen3.5:4b"] = ModelCapabilities(tools=True, thinking=True, vision=False, context_length=8192)

        class _ErrOllamaClient:
            def chat(self, **_kwargs):
                raise ollama.ResponseError(
                    "XML syntax error on line 3: element <function> closed by </parameter>",
                    status_code=-1,
                )

        prov.client = _ErrOllamaClient()
        dummy_tool = [{"type": "function", "function": {"name": "query_table", "parameters": {"type": "object", "properties": {}}}}]
        with self.assertRaises(ToolCallParseError):
            prov.chat("qwen3.5:4b", [{"role": "user", "content": "hi"}], tools=dummy_tool)
        self.assertTrue(prov.get_capabilities("qwen3.5:4b").tools)
        with self.assertRaises(ToolCallParseError):
            list(prov.stream_chat("qwen3.5:4b", [{"role": "user", "content": "hi"}], tools=dummy_tool))
        self.assertTrue(prov.get_capabilities("qwen3.5:4b").tools)

        # 2) Agent retry once at temperature=0.0 succeeds, and repeated failure falls back to direct with DuckDB schema + sample rows
        class _RetryOnceProvider:
            name = "fake-xml-retry"

            def __init__(self) -> None:
                self.chat_temps: list[float | None] = []
                self.stream_temps: list[float | None] = []
                self.chat_attempts = 0
                self.stream_attempts = 0

            def get_capabilities(self, model: str) -> ModelCapabilities:
                return ModelCapabilities(tools=True, thinking=False, vision=False, context_length=8192)

            def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
                self.chat_temps.append(kwargs.get("temperature"))
                self.chat_attempts += 1
                if self.chat_attempts == 1:
                    raise ToolCallParseError("XML syntax error on line 3: element <function> closed by </parameter>")
                return ChatResponse(content="Top items recovered after retry.")

            def stream_chat(self, model: str, messages: list[dict], **kwargs):
                self.stream_temps.append(kwargs.get("temperature"))
                self.stream_attempts += 1
                if self.stream_attempts == 1:
                    raise ToolCallParseError("XML syntax error on line 3: element <function> closed by </parameter>")
                yield StreamChunk(kind="token", text="Top items streamed after retry.")

        class _AlwaysFailToolsProvider:
            name = "fake-xml-fallback"

            def __init__(self) -> None:
                self.chat_calls: list[dict] = []
                self.stream_calls: list[dict] = []

            def get_capabilities(self, model: str) -> ModelCapabilities:
                return ModelCapabilities(tools=True, thinking=False, vision=False, context_length=8192)

            def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
                self.chat_calls.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
                if kwargs.get("tools"):
                    raise ToolCallParseError("XML syntax error on line 3: element <function> closed by </parameter>")
                return ChatResponse(content="Direct analyst chart fallback succeeded.")

            def stream_chat(self, model: str, messages: list[dict], **kwargs):
                self.stream_calls.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
                if kwargs.get("tools"):
                    raise ToolCallParseError("XML syntax error on line 3: element <function> closed by </parameter>")
                yield StreamChunk(kind="token", text="Direct analyst stream fallback succeeded.")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            logs_dir = root / "logs"
            csv_path = root / "Final_Dataset_Complete.csv"
            csv_path.write_text("item,total_value\nWidget A,500\nWidget B,300\n", encoding="utf-8")

            cfg = RagConfig(config_file=cfg_file, index_dir=idx_dir, logs_dir=logs_dir)
            store = WorkspaceManager(idx_dir).open_store("default")
            try:
                sync_paths([csv_path], store, FakeEmbedder(), cfg)

                retry_prov = _RetryOnceProvider()
                retry_agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), retry_prov)
                res_retry = retry_agent.ask(
                    "Find the top 10 items by total value",
                    assistant_mode="analyst",
                    log_trace=False,
                )
                self.assertEqual(res_retry.answer, "Top items recovered after retry.")
                self.assertEqual(retry_prov.chat_temps[1], 0.0)

                stream_retry = list(
                    retry_agent.ask_stream(
                        "Find the top 10 items by total value",
                        assistant_mode="analyst",
                        log_trace=False,
                    )
                )
                done_retry = next(e["result"] for e in stream_retry if e["type"] == "done")
                self.assertEqual(done_retry.answer, "Top items streamed after retry.")
                self.assertEqual(retry_prov.stream_temps[1], 0.0)
                self.assertTrue(any(e.get("text") == "Retrying tool call..." for e in stream_retry if e.get("type") == "status"))

                fb_prov = _AlwaysFailToolsProvider()
                fb_agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), fb_prov)
                res_fb = fb_agent.ask(
                    "Find the top 10 items by total value",
                    assistant_mode="analyst",
                    log_trace=False,
                )
                self.assertEqual(res_fb.answer, "Direct analyst chart fallback succeeded.")
                # System prompt in analyst mode includes DuckDB columns & direct fallback includes sample rows
                self.assertIn("total_value", fb_prov.chat_calls[0]["messages"][0]["content"])
                self.assertIsNone(fb_prov.chat_calls[-1]["kwargs"].get("tools"))
                self.assertIn("Widget A", fb_prov.chat_calls[-1]["messages"][-1]["content"])

                stream_fb = list(
                    fb_agent.ask_stream(
                        "Find the top 10 items by total value",
                        assistant_mode="analyst",
                        log_trace=False,
                    )
                )
                done_fb = next(e["result"] for e in stream_fb if e["type"] == "done")
                self.assertEqual(done_fb.answer, "Direct analyst stream fallback succeeded.")
                self.assertIsNone(fb_prov.stream_calls[-1]["kwargs"].get("tools"))
                self.assertIn("Widget A", fb_prov.stream_calls[-1]["messages"][-1]["content"])
            finally:
                store.close()

    def test_analyst_empty_synthesis_recovery_and_auto_chart(self) -> None:
        import json as _json
        from rag_agent.duckdb_tool import execute_table_query
        from rag_agent.providers.base import ChatResponse, ModelCapabilities, StreamChunk, ToolCall
        from rag_agent.workspaces import WorkspaceManager

        class _SilentSynthesisAnalystProvider:
            name = "fake-silent-analyst"

            def __init__(self) -> None:
                self.chat_calls: list[dict] = []
                self.stream_calls: list[dict] = []

            def get_capabilities(self, model: str) -> ModelCapabilities:
                return ModelCapabilities(tools=True, thinking=True, vision=False, context_length=8192)

            def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
                self.chat_calls.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
                if kwargs.get("tools"):
                    return ChatResponse(
                        content="",
                        thinking="Checking table rows.",
                        tool_calls=[
                            ToolCall(
                                id="call_1",
                                name="query_table",
                                arguments={"sql": "SELECT item, value FROM sales ORDER BY value DESC LIMIT 10"},
                            )
                        ],
                    )
                # Simulate local thinking model returning empty content during synthesis
                return ChatResponse(content="", thinking="Still thinking in reasoning channel only.")

            def stream_chat(self, model: str, messages: list[dict], **kwargs):
                self.stream_calls.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
                if kwargs.get("tools"):
                    yield StreamChunk(kind="thinking", text="Querying DuckDB...")
                    yield StreamChunk(
                        kind="tool_call",
                        tool_call=ToolCall(
                            id="call_s1",
                            name="query_table",
                            arguments={"sql": "SELECT item, value FROM sales ORDER BY value DESC LIMIT 10"},
                        ),
                    )
                    return
                # Simulate prose summary without ```chart fence during synthesis
                yield StreamChunk(kind="token", text="Here are the top items from the spreadsheet.")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            logs_dir = root / "logs"
            csv_path = root / "sales.csv"
            csv_path.write_text("item,value\nAlpha,900\nBeta,650\nGamma,420\n", encoding="utf-8")

            cfg = RagConfig(config_file=cfg_file, index_dir=idx_dir, logs_dir=logs_dir, max_agent_steps=1, think=True)
            store = WorkspaceManager(idx_dir).open_store("default")
            try:
                sync_paths([csv_path], store, FakeEmbedder(), cfg)

                # 1) execute_table_query returns lean table_names on success and full available_tables on error
                ok_res = _json.loads(execute_table_query(store, "SELECT item, value FROM sales ORDER BY value DESC"))
                self.assertNotIn("available_tables", ok_res)
                self.assertEqual(ok_res["table_names"], ["sales"])

                err_res = _json.loads(execute_table_query(store, "SELECT nonexistent_col FROM sales"))
                self.assertIn("error", err_res)
                self.assertIn("available_tables", err_res)

                # 2) Agent ask(): forces think=False on synthesis, recovers Markdown table + auto-appends horizontal_bar chart
                prov = _SilentSynthesisAnalystProvider()
                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), prov)
                q = "Find the top 10 items by total value and plot them as a horizontal bar chart."
                res = agent.ask(q, assistant_mode="analyst", log_trace=False)
                self.assertEqual(prov.chat_calls[-1]["kwargs"].get("think"), False)
                self.assertIn("Alpha", res.answer)
                self.assertIn("```chart", res.answer)
                self.assertIn('"type": "horizontal_bar"', res.answer)
                self.assertIn('"Alpha"', res.answer)

                # 3) Agent ask_stream(): forces think=False on synthesis and appends missing ```chart block as token
                stream_evs = list(agent.ask_stream(q, assistant_mode="analyst", log_trace=False))
                self.assertEqual(prov.stream_calls[-1]["kwargs"].get("think"), False)
                done_res = next(e["result"] for e in stream_evs if e["type"] == "done")
                self.assertIn("```chart", done_res.answer)
                self.assertIn('"type": "horizontal_bar"', done_res.answer)
                streamed_tokens = "".join(e.get("text", "") for e in stream_evs if e["type"] == "token")
                self.assertIn("```chart", streamed_tokens)
            finally:
                store.close()

    def test_chart_json_normalization_no_raw_json_no_duplicate(self) -> None:
        from rag_agent.agent import _ensure_analyst_chart, _normalize_chart_blocks_in_answer

        table_json = '{"columns":["country","spend"],"rows":[{"country":"US","spend":100},{"country":"CN","spend":50}]}'
        q = "Plot the top countries as a horizontal bar chart."

        # 1) Bare unfenced chart JSON becomes a ```chart fence and does NOT duplicate
        bare_answer = (
            "Top Countries:\n\n"
            '{\n  "type": "horizontal_bar",\n  "title": "Research Spending",\n'
            '  "labels": ["US", "CN"],\n  "values": [100, 50]\n}'
        )
        out_bare, extra_bare = _ensure_analyst_chart(q, bare_answer, table_json)
        self.assertEqual(extra_bare, "")
        self.assertEqual(out_bare.count("```chart"), 1)

        # 2) ```json fenced chart JSON becomes ```chart and does NOT duplicate
        json_fence = (
            "Top Countries:\n\n"
            '```json\n{"type": "horizontal_bar", "title": "Research Spending", "labels": ["US", "CN"], "values": [100, 50]}\n```'
        )
        norm_fence, had_fence = _normalize_chart_blocks_in_answer(json_fence)
        self.assertTrue(had_fence)
        self.assertNotIn("```json", norm_fence)
        self.assertEqual(norm_fence.count("```chart"), 1)
        out_fence, extra_fence = _ensure_analyst_chart(q, json_fence, table_json)
        self.assertEqual(extra_fence, "")
        self.assertEqual(out_fence.count("```chart"), 1)

        # 3) Frontend renderMarkdown & renderChartBlock hide raw JSON (even while streaming)
        api_js = (ROOT / "src" / "rag_agent" / "ui" / "core" / "api.js").read_text(encoding="utf-8")
        charts_js = (ROOT / "src" / "rag_agent" / "ui" / "core" / "charts.js").read_text(encoding="utf-8")
        self.assertIn("_isChartSpecJson", api_js)
        self.assertIn("_scanBalancedJsonLines", api_js)
        self.assertIn("Building visualization...", api_js)
        self.assertIn("Building visualization...", charts_js)
        self.assertNotIn('<pre class="small muted"', charts_js)

    def test_research_amode_fix_duckdb_na_nullstr_and_analyst_tool_priority(self) -> None:
        import json as _json
        from rag_agent.agent import ANALYST_SYSTEM_PROMPT
        from rag_agent.duckdb_tool import execute_table_query
        from rag_agent.providers.base import ModelCapabilities
        from rag_agent.workspaces import WorkspaceManager

        # 1) Deep Research planner fetch payload must NOT reference undefined `aMode`
        chat_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "chat.js").read_text(encoding="utf-8")
        plan_fn_start = chat_js.index("async function startResearchPlanFlow")
        send_fn_start = chat_js.index("async function sendChat")
        plan_fn_body = chat_js[plan_fn_start:send_fn_start]
        self.assertNotIn("aMode", plan_fn_body)
        self.assertIn("doc_ids: scopedDocIds", plan_fn_body)

        # 2) DuckDB CSV ingestion treats 'NA' as SQL NULL so numeric sorting/typing stays accurate
        class _DummyProv:
            name = "dummy-analyst-tools"

            def get_capabilities(self, model: str) -> ModelCapabilities:
                return ModelCapabilities(tools=True)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            logs_dir = root / "logs"
            csv_path = root / "metrics.csv"
            csv_path.write_text("country,val\nIndia,25.5\nMissingRow,NA\nUS,100\n", encoding="utf-8")

            cfg = RagConfig(config_file=cfg_file, index_dir=idx_dir, logs_dir=logs_dir)
            store = WorkspaceManager(idx_dir).open_store("default")
            try:
                sync_paths([csv_path], store, FakeEmbedder(), cfg)
                desc = _json.loads(execute_table_query(store, "DESCRIBE metrics"))
                val_col = next(r for r in desc["rows"] if r["column_name"] == "val")
                self.assertIn(val_col["column_type"].upper(), {"BIGINT", "DOUBLE", "INTEGER", "HUGEINT"})

                ordered = _json.loads(execute_table_query(store, "SELECT country, val FROM metrics ORDER BY val DESC NULLS LAST"))
                self.assertEqual([r["country"] for r in ordered["rows"]], ["US", "India", "MissingRow"])
                self.assertIsNone(ordered["rows"][2]["val"])

                # 3) Analyst mode puts query_table first and omits search_documents when tables exist
                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), _DummyProv())
                tool_names = [t["function"]["name"] for t in agent._active_tools("analyst")]
                self.assertGreaterEqual(len(tool_names), 1)
                self.assertEqual(tool_names[0], "query_table")
                self.assertNotIn("search_documents", tool_names)
                self.assertIn("never estimate sums, totals", ANALYST_SYSTEM_PROMPT.lower())
                self.assertIn("rank() over", ANALYST_SYSTEM_PROMPT.lower())
            finally:
                store.close()

    def test_quick_replies_and_anti_hallucination_all_four_modes(self) -> None:
        from rag_agent.workspaces import WorkspaceManager

        # 1. URL sanitizer preserves grounded links, images, citations, and code while stripping invented links
        cleaned = _strip_ungrounded_urls(
            (
                "See [Verified Guide](https://example.org/valid/) and [Fake Spec](https://invented.invalid/404). "
                "Chart image ![plot](https://cdn.example.org/plot.png) and cite [report.pdf, p.2].\n"
                "```bash\ncurl https://invented.invalid/in-code\n```"
            ),
            {"https://example.org/valid"},
        )
        self.assertIn("[Verified Guide](https://example.org/valid/)", cleaned)
        self.assertIn("Fake Spec.", cleaned)
        self.assertNotIn("https://invented.invalid/404", cleaned)
        self.assertIn("![plot](https://cdn.example.org/plot.png)", cleaned)
        self.assertIn("[report.pdf, p.2]", cleaned)
        self.assertIn("https://invented.invalid/in-code", cleaned)

        class _ModeCaptureProvider:
            name = "fake-4modes"

            def __init__(self, *, tools_enabled: bool = False, reply: str = "Direct answer.") -> None:
                self.tools_enabled = tools_enabled
                self.reply = reply
                self.chat_calls: list[dict] = []
                self.stream_calls: list[dict] = []

            def get_capabilities(self, model: str) -> ModelCapabilities:
                return ModelCapabilities(tools=self.tools_enabled, thinking=True, vision=False, context_length=8192)

            def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
                self.chat_calls.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
                return ChatResponse(content=self.reply, thinking="")

            def stream_chat(self, model: str, messages: list[dict], **kwargs):
                self.stream_calls.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
                if self.reply:
                    yield StreamChunk(kind="token", text=self.reply)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            logs_dir = root / "logs"
            doc_path = root / "spec.md"
            doc_path.write_text("# Spec\n\nApproved portal: https://docs.example.org/spec\nBudget: $500.\n", encoding="utf-8")
            csv_path = root / "sales.csv"
            csv_path.write_text("region,revenue\nNorth,420\nSouth,180\n", encoding="utf-8")

            cfg = RagConfig(
                config_file=cfg_file,
                index_dir=idx_dir,
                logs_dir=logs_dir,
                temperature=0.15,
                think=True,
                enable_web_search=True,
            )
            store = WorkspaceManager(idx_dir).open_store("default")
            try:
                sync_paths([doc_path, csv_path], store, FakeEmbedder(), cfg)

                # 2. General Chat quick replies turn think=False while complex prompts keep think=True
                gen_prov = _ModeCaptureProvider(
                    reply="Answer with [Trusted](https://example.org/web-ok) and [Fabricated](https://fake.example.com/nope)."
                )
                gen_agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), gen_prov)

                for quick_q in ("hi", "What can you do?", "What is the capital of France?", "Draft a short thank-you note"):
                    gen_agent.ask(quick_q, assistant_mode="general", force_web_search=False, log_trace=False)
                    self.assertFalse(gen_prov.chat_calls[-1]["kwargs"]["think"], f"Expected think=False for ask: {quick_q}")
                    list(gen_agent.ask_stream(quick_q, assistant_mode="general", force_web_search=False, log_trace=False))
                    self.assertFalse(gen_prov.stream_calls[-1]["kwargs"]["think"], f"Expected think=False for stream: {quick_q}")

                for deep_q in (
                    "Debug this Python async deadlock",
                    "Compare PostgreSQL vs SQLite trade-offs step by step",
                ):
                    gen_agent.ask(deep_q, assistant_mode="general", force_web_search=False, log_trace=False)
                    self.assertTrue(gen_prov.chat_calls[-1]["kwargs"]["think"], f"Expected think=True for ask: {deep_q}")
                    list(gen_agent.ask_stream(deep_q, assistant_mode="general", force_web_search=False, log_trace=False))
                    self.assertTrue(gen_prov.stream_calls[-1]["kwargs"]["think"], f"Expected think=True for stream: {deep_q}")

                # General Chat web search keeps grounded web URL and strips hallucinated URL
                mock_hits = [{"title": "Trusted", "url": "https://example.org/web-ok", "domain": "example.org", "snippet": "Verified.", "skip_enrich": "1"}]
                with patch("rag_agent.agent.search_web", return_value=mock_hits):
                    gen_res = gen_agent.ask("Latest widget release", assistant_mode="general", force_web_search=True, log_trace=False)
                    gen_stream = list(gen_agent.ask_stream("Latest widget release", assistant_mode="general", force_web_search=True, log_trace=False))
                self.assertIn("https://example.org/web-ok", gen_res.answer)
                self.assertNotIn("https://fake.example.com/nope", gen_res.answer)
                done_gen = next(e["result"] for e in gen_stream if e["type"] == "done")
                self.assertIn("https://example.org/web-ok", done_gen.answer)
                self.assertNotIn("https://fake.example.com/nope", done_gen.answer)

                # 3. Ask My Files (Direct RAG) keeps think=True, low temp, keeps doc URL, strips hallucinated URL
                rag_prov = _ModeCaptureProvider(
                    tools_enabled=False,
                    reply="Budget is $500 at [Spec Portal](https://docs.example.org/spec) not [Bad Link](https://hallucinated.org/x).",
                )
                rag_agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), rag_prov)
                rag_res = rag_agent.ask("What is the approved portal and budget?", assistant_mode="rag", log_trace=False)
                self.assertTrue(rag_prov.chat_calls[-1]["kwargs"]["think"])
                self.assertAlmostEqual(rag_prov.chat_calls[-1]["kwargs"]["temperature"], 0.15, places=2)
                self.assertIn("https://docs.example.org/spec", rag_res.answer)
                self.assertNotIn("https://hallucinated.org/x", rag_res.answer)

                rag_stream = list(rag_agent.ask_stream("What is the approved portal and budget?", assistant_mode="rag", log_trace=False))
                done_rag = next(e["result"] for e in rag_stream if e["type"] == "done")
                self.assertTrue(rag_prov.stream_calls[-1]["kwargs"]["think"])
                self.assertIn("https://docs.example.org/spec", done_rag.answer)
                self.assertNotIn("https://hallucinated.org/x", done_rag.answer)

                # 4. Data Analyst uses tighter temperature=0.1, keeps think=True, and strips hallucinated URLs
                analyst_prov = _ModeCaptureProvider(
                    tools_enabled=True,
                    reply="North revenue is 420. See [Fake Source](https://invented-bi.example/report).",
                )
                analyst_agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), analyst_prov)
                analyst_res = analyst_agent.ask("Show revenue by region", assistant_mode="analyst", log_trace=False)
                self.assertAlmostEqual(analyst_prov.chat_calls[-1]["kwargs"]["temperature"], 0.1, places=2)
                self.assertTrue(analyst_prov.chat_calls[-1]["kwargs"]["think"])
                self.assertNotIn("https://invented-bi.example/report", analyst_res.answer)

                # Custom temperature override still respected in analyst mode
                cfg_custom = RagConfig(
                    config_file=cfg_file,
                    index_dir=idx_dir,
                    logs_dir=logs_dir,
                    temperature=0.77,
                    think=True,
                    enable_web_search=True,
                )
                self.assertAlmostEqual(
                    RagAgent(cfg_custom, store, FakeEmbedder(), FakeReranker(), analyst_prov)._effective_temperature("analyst", ""),
                    0.77,
                    places=2,
                )

                # 5. Deep Research synthesis uses think=False, low temp <= 0.15, strips ungrounded URLs, and handles empty synthesis
                dr_prov = _ModeCaptureProvider(
                    reply="## Executive Summary\n\nVerified [Trusted](https://example.org/web-ok) vs [Guess](https://madeup.example/bad)."
                )
                dr_agent = RagAgent(cfg_custom, store, FakeEmbedder(), FakeReranker(), dr_prov)
                dr_plan = ResearchPlan.from_dict(
                    {
                        "topic": "Widget study",
                        "uses_web": True,
                        "sub_questions": [{"id": "sq_1", "question": "Widget benchmarks", "source_type": "web", "enabled": True}],
                    }
                )
                with patch("rag_agent.research.search_web", return_value=mock_hits):
                    dr_events = list(run_research_stream(dr_agent, "Widget study", dr_plan))
                dr_done = next(e["result"] for e in dr_events if e["type"] == "done")
                self.assertFalse(dr_prov.stream_calls[-1]["kwargs"]["think"])
                self.assertLessEqual(dr_prov.stream_calls[-1]["kwargs"]["temperature"], 0.15)
                self.assertIn("https://example.org/web-ok", dr_done.answer)
                self.assertNotIn("https://madeup.example/bad", dr_done.answer)

                # Empty synthesis recovery in Deep Research yields grounded findings fallback instead of blank answer
                empty_prov = _ModeCaptureProvider(reply="")
                empty_agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), empty_prov)
                with patch("rag_agent.research.search_web", return_value=mock_hits):
                    empty_events = list(run_research_stream(empty_agent, "Widget study", dr_plan))
                empty_done = next(e["result"] for e in empty_events if e["type"] == "done")
                self.assertIn("Research Findings Summary", empty_done.answer)
                self.assertIn("Widget benchmarks", empty_done.answer)
            finally:
                store.close()

    def test_critical_duckdb_sample_warning_analyst_direct_citations_pseudonym_and_vault_research(self) -> None:
        import json as _json
        import os as _os
        from fastapi.testclient import TestClient
        from rag_agent.agent import (
            ANALYST_DIRECT_SYSTEM_PROMPT,
            RagAgent,
            _format_chunks_for_tool,
            serialize_sources,
        )
        from rag_agent.duckdb_tool import execute_table_query
        from rag_agent.server import ServerRuntime, create_app
        from rag_agent.workspaces import WorkspaceManager

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            logs_dir = root / "logs"
            csv_path = root / "spending.csv"
            csv_path.write_text(
                "country,spending\nAlgeria,10\nArgentina,30\nUnited States,1000\nChina,500\n",
                encoding="utf-8",
            )
            cfg = RagConfig(
                config_file=cfg_file,
                index_dir=idx_dir,
                logs_dir=logs_dir,
                enable_web_search=True,
            )
            store = WorkspaceManager(idx_dir).open_store("default")
            try:
                sync_paths([csv_path], store, FakeEmbedder(), cfg)

                # 1. Unsorted SELECT ... LIMIT gets sample_warning; sorted/aggregate queries do NOT
                unsorted = _json.loads(execute_table_query(store, "SELECT * FROM spending LIMIT 2"))
                self.assertIn("sample_warning", unsorted)
                self.assertIn("UNSORTED SAMPLE ONLY", unsorted["sample_warning"])

                sorted_q = _json.loads(execute_table_query(store, "SELECT country, spending FROM spending ORDER BY spending DESC NULLS LAST LIMIT 2"))
                self.assertNotIn("sample_warning", sorted_q)
                agg_q = _json.loads(execute_table_query(store, "SELECT COUNT(*) AS n FROM spending LIMIT 1"))
                self.assertNotIn("sample_warning", agg_q)

                # 2. Meta typo matching, Analyst table context + row count + direct tool-less prompt + pseudonym restore + safe section formatting
                self.assertEqual(classify_general_intent("how cvan you help me?")[0], "meta")

                class _DirectNoToolsProvider:
                    name = "fake-notools"

                    def get_capabilities(self, model: str) -> ModelCapabilities:
                        return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

                    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
                        return ChatResponse(content="Schema only.", thinking="")

                    def stream_chat(self, model: str, messages: list[dict], **kwargs):
                        yield StreamChunk(kind="token", text="Schema only.")

                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), _DirectNoToolsProvider())
                ctx_str = agent._build_analyst_table_context(include_sample_rows=True)
                self.assertIn("4 rows", ctx_str)
                self.assertIn("unsorted sample rows (4; NOT ranked", ctx_str)

                sys_direct_analyst = agent._system_prompt(direct=True, assistant_mode="analyst")
                self.assertIn("Live SQL tool execution is unavailable", sys_direct_analyst)
                self.assertIn("Nullis Data Analyst", sys_direct_analyst)

                class _FakeVault:
                    def restore(self, txt: str) -> dict:
                        return {"ok": True, "text": txt.replace("[[EMAIL_1]]", "alice@example.org"), "restored_count": 1}

                self.assertEqual(
                    agent._restore_pseudonymized_text("Contact [[EMAIL_1]]", {"vault": _FakeVault()}),
                    "Contact alice@example.org",
                )

                # 3. Missing 'section' in saved doc_hits never raises KeyError
                partial_chunk = [{"doc_id": "d1", "filename": "a.pdf", "page": 2, "chunk_index": 1, "text": "hello"}]
                self.assertEqual(serialize_sources(partial_chunk)[0]["section"], "")
                self.assertIn("section=", _format_chunks_for_tool(partial_chunk, include_score=False))
            finally:
                store.close()

            # 4. Vault-locked /api/research/plan and /api/research/stream must NOT write plaintext store.db or chats.db
            idx2 = root / "locked_idx"
            idx2.mkdir(parents=True, exist_ok=True)
            cfg2 = root / "cfg2.json"
            cfg2.write_text("{}", encoding="utf-8")
            (idx2 / "vault_meta.json").write_text(
                _json.dumps({"initialized": True, "locked": True, "sealed_files": ["chats.db", "default/store.db"]}),
                encoding="utf-8",
            )
            (idx2 / "chats.db.nlsv").write_bytes(b"sealed")
            (idx2 / "default").mkdir(parents=True, exist_ok=True)
            (idx2 / "default" / "store.db.nlsv").write_bytes(b"sealed")

            class _VaultResearchProvider:
                name = "fake-vault-res"

                def get_capabilities(self, model: str) -> ModelCapabilities:
                    return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

                def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
                    return ChatResponse(content='{"topic":"T","uses_web":true,"sub_questions":[{"id":"sq_1","question":"Q","source_type":"web"}]}')

                def stream_chat(self, model: str, messages: list[dict], **kwargs):
                    yield StreamChunk(kind="token", text="## Executive Summary\n\nEphemeral web answer.")

            with patch.dict(
                _os.environ,
                {
                    "RAG_DISABLE_WATCHER": "1",
                    "RAG_CONFIG_FILE": str(cfg2),
                    "RAG_INDEX_DIR": str(idx2),
                    "RAG_LOGS_DIR": str(root / "logs2"),
                    "RAG_ENABLE_WEB_SEARCH": "1",
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=cfg2,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: _VaultResearchProvider(),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    rp = client.post("/api/research/plan", json={"question": "Web topic", "web_search": True})
                    self.assertEqual(rp.status_code, 200, rp.text)
                    self.assertFalse((idx2 / "default" / "store.db").exists())

                    with patch(
                        "rag_agent.research.search_web",
                        return_value=[{"title": "R", "url": "https://example.org/w", "domain": "example.org", "snippet": "OK"}],
                    ):
                        rs = client.post(
                            "/api/research/stream",
                            json={"question": "Web topic", "plan": rp.json()["plan"], "web_search": True},
                        )
                    self.assertEqual(rs.status_code, 200, rs.text)
                    self.assertIn("event: done", rs.text)
                    self.assertFalse((idx2 / "chats.db").exists())
                    self.assertFalse((idx2 / "default" / "store.db").exists())
                    self.assertFalse((idx2 / "memory.db").exists())

    def test_high_and_medium_duckdb_provider_research_scope_and_chart_fixes(self) -> None:
        import json as _json
        import os as _os
        import threading
        import time as _time
        import httpx
        from fastapi.testclient import TestClient
        from rag_agent.duckdb_tool import validate_readonly_sql
        from rag_agent.extractor import batch_extract
        from rag_agent.providers.base import ToolCallParseError
        from rag_agent.providers.openai_compat import OpenAICompatibleProvider, _parse_openai_tool_calls
        from rag_agent.research import generate_research_plan
        from rag_agent.server import ServerRuntime, create_app
        from rag_agent.workspaces import WorkspaceManager

        # 1. DuckDB firewall allows scalar REPLACE(...) & keyword-named table 'export' while blocking double-quoted builtins
        self.assertIn("REPLACE", validate_readonly_sql("SELECT REPLACE(price, '$', '') FROM export"))
        for bad_q in (
            'SELECT * FROM "duckdb_settings"()',
            'SELECT "current_setting"(\'memory_limit\')',
            "UPDATE t SET x = 1",
        ):
            with self.assertRaises(ValueError):
                validate_readonly_sql(bad_q)

        # 2. OpenAICompatibleProvider raises ToolCallParseError (keeps caps.tools=True), rejects bad JSON args & SSE error chunk
        def _handler(request: httpx.Request) -> httpx.Response:
            body = _json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                sse = 'data: {"error": {"message": "upstream stream died"}}\n\ndata: [DONE]\n\n'
                return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
            return httpx.Response(400, text='{"error": "Failed to parse tool call arguments"}')

        prov_oai = OpenAICompatibleProvider(
            base_url="http://mock.local/v1",
            transport=httpx.MockTransport(_handler),
        )
        try:
            with self.assertRaises(ToolCallParseError):
                prov_oai.chat(
                    "qwen3.5",
                    [{"role": "user", "content": "hi"}],
                    tools=[{"type": "function", "function": {"name": "query_table", "parameters": {}}}],
                )
            self.assertTrue(prov_oai.get_capabilities("qwen3.5").tools)

            with self.assertRaises(ToolCallParseError):
                _parse_openai_tool_calls([{"id": "1", "function": {"name": "query_table", "arguments": "{bad_json"}}])

            with self.assertRaises(RuntimeError):
                list(prov_oai.stream_chat("qwen3.5", [{"role": "user", "content": "hi"}]))
        finally:
            prov_oai.close()

        # 3. Direct RAG empty_scope, batch_extract(doc_ids=[]), Research planner hook + cancel flush + chart normalization + HTTP 503
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            logs_dir = root / "logs"
            md_doc = root / "notes.md"
            md_doc.write_text("# Notes\n\nAlpha metric is 42.\n", encoding="utf-8")
            csv_doc = root / "export.csv"
            csv_doc.write_text("item,val\nA,10\n", encoding="utf-8")

            cfg = RagConfig(
                config_file=cfg_file,
                index_dir=idx_dir,
                logs_dir=logs_dir,
                enable_web_search=True,
                rag_mode="direct",
            )
            store = WorkspaceManager(idx_dir).open_store("default")
            try:
                sync_paths([md_doc, csv_doc], store, FakeEmbedder(), cfg)

                class _ChartHookProv:
                    name = "fake-chart-hook"

                    def get_capabilities(self, model: str) -> ModelCapabilities:
                        return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

                    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
                        return ChatResponse(
                            content='```json\n{"type":"bar","title":"T","labels":["A","B"],"values":[10,20]}\n```',
                            thinking="",
                        )

                    def stream_chat(self, model: str, messages: list[dict], **kwargs):
                        yield StreamChunk(
                            kind="token",
                            text='## Executive Summary\n\n```json\n{"type":"bar","title":"T","labels":["A","B"],"values":[10,20]}\n```',
                        )

                ag = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), _ChartHookProv())

                # Direct RAG ask(..., doc_ids=[]) returns empty-scope message without calling provider
                empty_res = ag.ask("What is Alpha metric?", assistant_mode="rag", doc_ids=[], log_trace=False)
                self.assertIn("No workspace files are currently selected", empty_res.answer)

                # batch_extract(doc_ids=[]) processes 0 docs cleanly
                ext_empty = batch_extract(store, FakeEmbedder(), FakeReranker(), _ChartHookProv(), cfg, fields=["item"], doc_ids=[])
                self.assertEqual(ext_empty["extracted_docs"], 0)
                self.assertEqual(ext_empty["rows"], [])

                # Direct non-RAG normalizes ```json chart -> ```chart
                gen_chart_res = ag.ask("Plot comparison", assistant_mode="general", force_web_search=False, log_trace=False)
                self.assertIn("```chart", gen_chart_res.answer)

                # Research planner invokes _prepare_llm_messages & synthesis normalizes ```json chart -> ```chart
                prep_purposes: list[str] = []
                orig_prep = ag._prepare_llm_messages

                def _spy_prep(msgs, *, purpose="", pseudo_state=None):
                    prep_purposes.append(purpose)
                    return orig_prep(msgs, purpose=purpose, pseudo_state=pseudo_state)

                with patch.object(ag, "_prepare_llm_messages", side_effect=_spy_prep):
                    generate_research_plan(ag, "Test topic", uses_web=True)
                self.assertIn("research_plan", prep_purposes)

                # Parallel web cancel flushes completed findings instead of returning empty findings=[]
                cancel_ev = threading.Event()

                def _slow_and_fast(q: str, max_results: int = 6):
                    if "One" in q:
                        return [{"title": "Fast", "url": "https://example.org/fast", "domain": "example.org", "snippet": "Fast hit."}]
                    _time.sleep(0.15)
                    cancel_ev.set()
                    return [{"title": "Slow", "url": "https://example.org/slow", "domain": "example.org", "snippet": "Slow hit."}]

                plan_par = ResearchPlan.from_dict(
                    {
                        "topic": "Parallel cancel",
                        "uses_web": True,
                        "sub_questions": [
                            {"id": "sq_1", "question": "Query One", "source_type": "web", "enabled": True},
                            {"id": "sq_2", "question": "Query Two", "source_type": "web", "enabled": True},
                        ],
                    }
                )
                with patch("rag_agent.research.search_web", side_effect=_slow_and_fast):
                    par_events = list(run_research_stream(ag, "Parallel cancel", plan_par, cancel_event=cancel_ev))
                stopped_ev = next(e for e in par_events if e["type"] == "stopped")
                self.assertGreaterEqual(len(stopped_ev["findings"]), 1)

                # Research synthesis normalizes ```json chart -> ```chart and data sub-question handles table named 'export'
                plan_data = ResearchPlan.from_dict(
                    {
                        "topic": "Export table",
                        "uses_web": False,
                        "uses_local_docs": True,
                        "sub_questions": [{"id": "sq_d", "question": "Check export table", "source_type": "data", "enabled": True}],
                    }
                )
                data_events = list(run_research_stream(ag, "Export table", plan_data))
                done_data = next(e["result"] for e in data_events if e["type"] == "done")
                self.assertIn("```chart", done_data.answer)
            finally:
                store.close()

            # 4. httpx.ConnectError in /api/chat returns HTTP 503 instead of unhandled 500
            cfg_file.write_text("{}", encoding="utf-8")

            class _OfflineConnectProv:
                name = "offline-httpx"

                def get_capabilities(self, model: str) -> ModelCapabilities:
                    return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

                def chat(self, model: str, messages: list[dict], **kwargs):
                    raise httpx.ConnectError("connection refused")

            with patch.dict(
                _os.environ,
                {
                    "RAG_DISABLE_WATCHER": "1",
                    "RAG_CONFIG_FILE": str(cfg_file),
                    "RAG_INDEX_DIR": str(idx_dir),
                    "RAG_LOGS_DIR": str(logs_dir),
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: _OfflineConnectProv(),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    r_err = client.post("/api/chat", json={"question": "hi", "assistant_mode": "general"})
                    self.assertEqual(r_err.status_code, 503, r_err.text)

    def test_low_fixes_starter_grid_urls_analyst_embed_hf_reconnect_and_extract_fields(self) -> None:
        """Regressions for the 2x2 starter grid + 8 Core Low fixes."""
        import os as _os
        from fastapi.testclient import TestClient
        from rag_agent.agent import _collect_allowed_urls
        from rag_agent.extractor import batch_extract
        from rag_agent.server.app import ServerRuntime, create_app

        # 1. UI static regressions: balanced index.html, cache-busted CSS/JS, 2x2 starter grid,
        # extract upgrade button hidden on Pro, chat empty fallback & _openThreadSeq race guard.
        ui_dir = ROOT / "src" / "rag_agent" / "ui"
        index_html = (ui_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn('/static/app.css?v=', index_html)
        self.assertIn('/static/main.js?v=', index_html)
        self.assertNotIn("</dialog>\n    </div>\n  </div>", index_html.replace("\r\n", "\n"))
        self.assertEqual(index_html.count("<div"), index_html.count("</div>"))

        app_css = (ui_dir / "app.css").read_text(encoding="utf-8")
        self.assertIn(".starter-grid:has(> .starter-card:nth-child(4):last-child)", app_css)
        bento_idx = app_css.rindex(".starter-bento {")
        self.assertIn("repeat(2, minmax(0, 1fr))", app_css[bento_idx : bento_idx + 180])

        extract_js = (ui_dir / "views" / "extract.js").read_text(encoding="utf-8")
        self.assertIn("Extracts structured fields across all indexed files in this project.", extract_js)
        self.assertNotIn("btn-extract-upgrade-pro", extract_js)

        chat_js = (ui_dir / "views" / "chat.js").read_text(encoding="utf-8")
        self.assertIn("let _openThreadSeq = 0;", chat_js)
        self.assertIn("if (reqSeq !== _openThreadSeq) return;", chat_js)
        self.assertIn("No report text was generated for this run.", chat_js)
        self.assertNotIn("if (finalMeta.answer !== undefined) {\n        const renderedSource", chat_js)
        self.assertIn('{ msg_id: "", content: answerText, bookmarked: false, feedback_rating: 0 },\n        displayQuestion', chat_js)

        # 2. Balanced-parenthesis Wikipedia URLs survive _collect_allowed_urls + _strip_ungrounded_urls
        wiki_url = "https://en.wikipedia.org/wiki/Nullis_(software)"
        bad_wiki_url = "https://en.wikipedia.org/wiki/Unverified_(fake)"
        allowed = _collect_allowed_urls(
            web_sources=[{"title": "Wiki", "url": wiki_url, "snippet": "About software."}],
            texts=[f"Check ({wiki_url}) for details."],
        )
        self.assertIn(wiki_url, allowed)
        cleaned = _strip_ungrounded_urls(
            f"Read [Wiki]({wiki_url}). Ignore [Bad]({bad_wiki_url}).",
            allowed,
        )
        self.assertIn(f"[Wiki]({wiki_url})", cleaned)
        self.assertNotIn(bad_wiki_url, cleaned)
        self.assertNotIn("[Bad](", cleaned)
        self.assertIn("Ignore Bad.", cleaned)

        from rag_agent.workspaces import WorkspaceManager

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            logs_dir = root / "logs"
            cfg_file.write_text("{}", encoding="utf-8")

            # 3. Analyst SQL mode skips validate_embed_compatibility when DuckDB tables exist
            csv_path = root / "sales.csv"
            csv_path.write_text("item,total\nAlpha,100\nBeta,200\n", encoding="utf-8")
            cfg = RagConfig(config_file=cfg_file, index_dir=idx_dir, logs_dir=logs_dir)
            store = WorkspaceManager(idx_dir).open_store("default")
            try:
                sync_paths([csv_path], store, FakeEmbedder(), cfg)
                prov = _CapturingGeneralProvider(reply='{"Item": "Alpha", "Total": "100"}')
                cfg_mismatch = RagConfig(
                    config_file=cfg_file,
                    index_dir=idx_dir,
                    logs_dir=logs_dir,
                    embed_model="new-different-embed-model",
                )
                ag = RagAgent(cfg_mismatch, store, FakeEmbedder(), FakeReranker(), prov)
                res_analyst = ag.ask("Inspect the sales table", assistant_mode="analyst")
                self.assertIn("Alpha", res_analyst.answer)
                stream_events = list(ag.ask_stream("Inspect the sales table", assistant_mode="analyst"))
                self.assertTrue(any(e["type"] == "done" for e in stream_events))

                # 4. batch_extract rejects reserved field names and deduplicates case-insensitively
                with self.assertRaises(ValueError):
                    batch_extract(
                        store=store,
                        embedder=FakeEmbedder(),
                        reranker=FakeReranker(),
                        provider=prov,
                        config=cfg,
                        fields=["vendor", "_rationale", "doc_id"],
                    )
                dedup_res = batch_extract(
                    store=store,
                    embedder=FakeEmbedder(),
                    reranker=FakeReranker(),
                    provider=prov,
                    config=cfg,
                    fields=["Item", "item", "Total"],
                )
                self.assertEqual(dedup_res["fields"], ["Item", "Total"])
            finally:
                store.close()

            # 5. /api/providers/reconnect with huggingface & 0 local .gguf files returns clean error (no IndexError)
            hf_dir = root / "hf_empty_models"
            hf_dir.mkdir(parents=True, exist_ok=True)
            cfg_hf = {"provider": "huggingface", "hf_models_dir": str(hf_dir), "llm_model": ""}
            cfg_file.write_text(__import__("json").dumps(cfg_hf), encoding="utf-8")
            class _EmptyModelsProvider(_CapturingGeneralProvider):
                def list_models(self, include_capabilities: bool = False):
                    return []

            with patch.dict(
                _os.environ,
                {
                    "RAG_DISABLE_WATCHER": "1",
                    "RAG_CONFIG_FILE": str(cfg_file),
                    "RAG_INDEX_DIR": str(idx_dir / "hf"),
                    "RAG_LOGS_DIR": str(logs_dir / "hf"),
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: _EmptyModelsProvider(),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    r_rec = client.post("/api/providers/reconnect", json={"auto_start": True})
                    self.assertEqual(r_rec.status_code, 200, r_rec.text)
                    payload = r_rec.json()
                    self.assertFalse(payload["ok"])
                    self.assertIn("No Hugging Face .gguf models", payload["error"])

    def test_upgraded_general_chat_12_intents_zero_tool_fast_path_adaptive_think_and_followup_chips(self) -> None:
        """Verify upgraded General Chat 12-intent routing, zero-tool fast path, adaptive thinking, and steer chips."""
        from rag_agent.providers.base import ModelCapabilities

        # 1. All 12 intents route to tailored playbooks
        expected_intents = {
            "hello!": "greeting",
            "What can you do?": "meta",
            "What is 17% of 4,380?": "math",
            "Calculate 245 * 18": "math",
            "Fix this Python KeyError bug": "coding",
            "Translate 'Good morning, how are you?' to Czech": "translation",
            "Draft a clear partner update email": "writing",
            "Brainstorm 5 weekend project ideas for Python": "brainstorm",
            "Compare PostgreSQL vs SQLite trade-offs": "analysis",
            "How do I set up SSH keys on Windows?": "howto",
            "Explain DNS resolution simply": "explain",
            "Tell me something interesting about octopuses": "conversational",
        }
        for q, expected in expected_intents.items():
            got, _ = classify_general_intent(q)
            self.assertEqual(got, expected, f"Expected intent '{expected}' for '{q}', got '{got}'")
        self.assertEqual(
            classify_general_intent("Summarize attached notes", has_attachments=True)[0],
            "attached_file",
        )
        self.assertEqual(
            classify_general_intent("From my files, summarize deadlines", has_local_docs=True)[0],
            "local_docs",
        )

        # 2. Zero-tool fast path + adaptive thinking + web-note restraint + streaming status
        class _ToolCapableProv(_CapturingGeneralProvider):
            def get_capabilities(self, model: str) -> ModelCapabilities:
                return ModelCapabilities(tools=True, thinking=True, vision=False, context_length=8192)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            store = HybridStore(idx_dir / "default.db")
            try:
                cfg = RagConfig(
                    config_file=root / "config.json",
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    temperature=0.15,
                    think=True,
                    enable_web_search=True,
                    enable_python_tool=True,
                )
                prov = _ToolCapableProv(reply="Here is a clean, detailed answer for your question.")
                mem = MemoryStore(idx_dir / "memory.db")
                try:
                    ag = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), prov, memory_store=mem)

                    # Zero-tool fast path on writing, explain, brainstorm, howto, translation, conversational
                    for fast_q in (
                        "Draft a thank-you note to my manager",
                        "Explain how TLS certificates work simply",
                        "Brainstorm 5 gift ideas for a coffee lover",
                        "How do I check open TCP ports on Windows?",
                        "Translate hello to French",
                        "What is the capital of Portugal?",
                    ):
                        ag.ask(fast_q, assistant_mode="general", force_web_search=False, log_trace=False)
                        self.assertIsNone(prov.chat_calls[-1]["kwargs"].get("tools"), fast_q)

                    # Math triggers run_python_calc AND adaptive think=True
                    ag.ask("What is 17% of 4,380?", assistant_mode="general", force_web_search=False, log_trace=False)
                    math_tools = [t["function"]["name"] for t in (prov.chat_calls[-1]["kwargs"].get("tools") or [])]
                    self.assertIn("run_python_calc", math_tools)
                    self.assertNotIn("save_user_memory", math_tools)
                    self.assertTrue(prov.chat_calls[-1]["kwargs"]["think"])

                    # 22-word casual explain keeps think=False (expanded threshold > 35 words)
                    ag.ask(
                        "Tell me about the history of espresso machines in Italy and why brass boilers became so popular in classic cafes",
                        assistant_mode="general",
                        force_web_search=False,
                        log_trace=False,
                    )
                    self.assertFalse(prov.chat_calls[-1]["kwargs"]["think"])

                    # Explicit remember attaches save_user_memory
                    ag.ask("Remember that I prefer concise replies", assistant_mode="general", force_web_search=False, log_trace=False)
                    mem_tools = [t["function"]["name"] for t in (prov.chat_calls[-1]["kwargs"].get("tools") or [])]
                    self.assertIn("save_user_memory", mem_tools)

                    # Stream zero-tool fast path omits tools & yields generating status (not Agent step 1...)
                    evs = list(ag.ask_stream("Explain recursion simply", assistant_mode="general", force_web_search=False, log_trace=False))
                    self.assertIsNone(prov.stream_calls[-1]["kwargs"].get("tools"))
                    statuses = [e.get("text", "") for e in evs if e.get("type") == "status"]
                    self.assertTrue(any("Generating response" in s for s in statuses), statuses)
                    self.assertFalse(any("Agent step 1" in s for s in statuses), statuses)
                finally:
                    mem.close()
            finally:
                store.close()

        # 3. UI follow-up steer chips + CSS + cache buster check
        ui_dir = ROOT / "src" / "rag_agent" / "ui"
        chat_js = (ui_dir / "views" / "chat.js").read_text(encoding="utf-8")
        app_css = (ui_dir / "app.css").read_text(encoding="utf-8")
        index_html = (ui_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn("GENERAL_FOLLOWUP_ACTIONS", chat_js)
        self.assertIn("renderGeneralFollowupBar", chat_js)
        for lbl in ("Simpler", "More detail", "Examples", "Table"):
            self.assertIn(f'label: "{lbl}"', chat_js)
        self.assertIn(".general-followup-bar", app_css)
        self.assertIn(".followup-chip", app_css)
        self.assertIn("/static/app.css?v=0.2.6", index_html)

    def test_background_multithread_streaming_sse_thread_event_and_ui(self) -> None:
        """Verify SSE emits early event: thread before event: done and UI detaches/reattaches per thread."""
        import json as _json
        import os as _os
        from fastapi.testclient import TestClient
        from rag_agent.server.app import ServerRuntime, create_app

        # 1. Backend /api/chat/stream emits `event: thread` immediately after saving the user turn
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            logs_dir = root / "logs"
            cfg_file.write_text("{}", encoding="utf-8")
            with patch.dict(
                _os.environ,
                {
                    "RAG_DISABLE_WATCHER": "1",
                    "RAG_CONFIG_FILE": str(cfg_file),
                    "RAG_INDEX_DIR": str(idx_dir),
                    "RAG_LOGS_DIR": str(logs_dir),
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: _CapturingGeneralProvider(reply="Background-safe stream answer."),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    res = client.post(
                        "/api/chat/stream",
                        json={"question": "Explain how background streams work", "assistant_mode": "general"},
                    )
                    self.assertEqual(res.status_code, 200, res.text)
                    frames = [f.strip() for f in res.text.split("\n\n") if f.strip()]
                    events = []
                    for frame in frames:
                        ev_name = ""
                        data_obj = {}
                        for ln in frame.splitlines():
                            if ln.startswith("event:"):
                                ev_name = ln[6:].strip()
                            elif ln.startswith("data:"):
                                data_obj = _json.loads(ln[5:].strip())
                        events.append((ev_name, data_obj))
                    ev_names = [e[0] for e in events]
                    self.assertIn("thread", ev_names)
                    self.assertIn("done", ev_names)
                    thread_idx = ev_names.index("thread")
                    done_idx = ev_names.index("done")
                    self.assertLess(thread_idx, done_idx)
                    emitted_tid = events[thread_idx][1]["thread_id"]
                    self.assertTrue(emitted_tid)
                    self.assertEqual(events[done_idx][1]["thread_id"], emitted_tid)

                    saved = client.get(f"/api/threads/{emitted_tid}")
                    self.assertEqual(saved.status_code, 200)
                    msgs = saved.json()["messages"]
                    self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
                    self.assertIn("Background-safe stream answer.", msgs[1]["content"])

        # 2. UI per-thread background stream tracking, detach on switch, reattach, and sidebar pulse
        ui_dir = ROOT / "src" / "rag_agent" / "ui"
        chat_js = (ui_dir / "views" / "chat.js").read_text(encoding="utf-8")
        app_css = (ui_dir / "app.css").read_text(encoding="utf-8")
        for sym in (
            "_activeStreams = new Map()",
            "detachVisibleStreamUi",
            "reattachRunToFeed",
            "bindRunThreadId",
            'evName === "thread"',
            "thread-running-dot",
        ):
            self.assertIn(sym, chat_js)
        self.assertIn(".thread-running-dot", app_css)
        open_idx = chat_js.index("async function openThread(threadId)")
        open_head = chat_js[open_idx : open_idx + 120]
        self.assertIn("detachVisibleStreamUi()", open_head)
        self.assertNotIn("cancelActiveStream()", open_head)
        reset_idx = chat_js.index("const resetNewChat = () =>")
        reset_head = chat_js[reset_idx : reset_idx + 120]
        self.assertIn("detachVisibleStreamUi()", reset_head)
        self.assertNotIn("cancelActiveStream()", reset_head)

    def test_gemma3_strict_role_normalization_retry_vision_and_downloaded_models_section(self) -> None:
        import json as _json

        import httpx

        from rag_agent.providers.base import ToolUnsupportedError
        from rag_agent.providers.hf_local import HFLocalProvider
        from rag_agent.providers.openai_compat import OpenAICompatibleProvider, _to_openai_messages

        # 1. Message role normalization for strict Gemma-3 Jinja templates
        raw_msgs = [
            {"role": "assistant", "content": "Orphan greeting"},
            {"role": "system", "content": "Sys A"},
            {"role": "user", "content": "First question"},
            {"role": "user", "content": "Extra detail"},
            {"role": "system", "content": "Sys B"},
            {"role": "assistant", "content": "Part 1"},
            {"role": "assistant", "content": "Part 2"},
            {"role": "user", "content": "Follow-up"},
        ]
        norm = _to_openai_messages(raw_msgs)
        self.assertEqual([m["role"] for m in norm], ["system", "user", "assistant", "user"])
        self.assertEqual(norm[0]["content"], "Sys A\n\nSys B")
        self.assertEqual(norm[1]["content"], "First question\n\nExtra detail")
        self.assertEqual(norm[2]["content"], "Part 1\n\nPart 2")
        self.assertEqual(norm[3]["content"], "Follow-up")

        # 2. 400 template error with tools raises ToolUnsupportedError; without tools retries with merged system->user
        seen_payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = _json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            roles = [m["role"] for m in body["messages"]]
            if body.get("tools"):
                return httpx.Response(
                    400,
                    json={"error": {"message": "Conversation roles must alternate user/assistant"}},
                )
            if "system" in roles:
                return httpx.Response(
                    400,
                    json={"error": {"message": "Unable to generate parser for this template: system role not supported"}},
                )
            if body.get("stream"):
                sse = 'data: {"choices":[{"delta":{"content":"Gemma streamed ok"}}]}\n\ndata: [DONE]\n\n'
                return httpx.Response(200, content=sse.encode("utf-8"), headers={"Content-Type": "text/event-stream"})
            return httpx.Response(200, json={"choices": [{"message": {"content": "Gemma chat ok"}}]})

        prov = OpenAICompatibleProvider(
            base_url="http://127.0.0.1:53628/v1",
            transport=httpx.MockTransport(handler),
            supports_thinking_toggle=True,
        )
        try:
            with self.assertRaises(ToolUnsupportedError):
                prov.chat(
                    "gemma-3-270m",
                    [{"role": "user", "content": "hi"}],
                    tools=[{"type": "function", "function": {"name": "x"}}],
                )
            self.assertFalse(prov.get_capabilities("gemma-3-270m").tools)

            chat_res = prov.chat(
                "gemma-3-270m",
                [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "hi"}],
                tools=None,
            )
            self.assertEqual(chat_res.content, "Gemma chat ok")
            self.assertEqual(seen_payloads[-1]["messages"], [{"role": "user", "content": "Be concise.\n\nhi"}])
            self.assertNotIn("chat_template_kwargs", seen_payloads[-1])

            stream_tokens = [
                c.text
                for c in prov.stream_chat(
                    "gemma-3-270m",
                    [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "hi"}],
                    tools=None,
                )
                if c.kind == "token"
            ]
            self.assertEqual("".join(stream_tokens), "Gemma streamed ok")

            # Non-template 400 exposes server JSON error detail rather than generic MDN URL
            def bad_handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(400, json={"error": {"message": "context length exceeded"}})

            err_prov = OpenAICompatibleProvider(
                base_url="http://127.0.0.1:53628/v1",
                transport=httpx.MockTransport(bad_handler),
            )
            try:
                with self.assertRaises(RuntimeError) as ctx:
                    err_prov.chat("m", [{"role": "user", "content": "hi"}])
                self.assertIn("context length exceeded", str(ctx.exception))
                self.assertNotIn("developer.mozilla.org", str(ctx.exception))
            finally:
                err_prov.close()
        finally:
            prov.close()

        # 3. gemma-3-270m without mmproj must not claim vision=True
        with tempfile.TemporaryDirectory() as tmp:
            hf = HFLocalProvider(models_dir=Path(tmp))
            self.assertFalse(hf.get_capabilities("gemma-3-270m-it-UD-IQ2_XXS.gguf").vision)

        # 4. Prominent Downloaded Models section appears above catalog grid in models.js
        models_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "models.js").read_text(encoding="utf-8")
        self.assertIn("hf-downloaded-section", models_js)
        self.assertIn("hf-downloaded-count", models_js)
        self.assertIn("btn-hf-jump-catalog", models_js)
        self.assertLess(models_js.index('id="hf-downloaded-section"'), models_js.index('id="hf-catalog-grid"'))

    def test_v026_backend_and_frontend_audit_bugfixes(self) -> None:
        import json as _json
        import os as _os
        import threading
        import time

        import httpx
        from fastapi.testclient import TestClient

        from rag_agent.duckdb_tool import execute_table_query
        from rag_agent.model_hub import HFDownloadManager, load_models_catalog_payload, refresh_catalog_from_url
        from rag_agent.providers.base import ToolUnsupportedError
        from rag_agent.providers.hf_local import HFLocalProvider
        from rag_agent.providers.openai_compat import OpenAICompatibleProvider
        from rag_agent.server.app import ServerRuntime, create_app

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            cfg_file = root / "config.json"

            # 1. /api/onboarding/geo-samples must return 423 when vault is locked
            store = HybridStore(idx_dir / "default.db")
            doc_a = root / "sales_a.csv"
            doc_b = root / "sales_b.csv"
            doc_a.write_text("item,val\nalpha,10\n", encoding="utf-8")
            doc_b.write_text("item,val\nbeta,99\n", encoding="utf-8")
            sync_paths([doc_a, doc_b], store, FakeEmbedder(), RagConfig(config_file=cfg_file, index_dir=idx_dir, logs_dir=root / "logs"))
            docs = {d["filename"]: d["doc_id"] for d in store.list_documents()}

            # 2. doc_ids enforcement in execute_table_query and read_surrounding_context
            scoped_ok = _json.loads(
                execute_table_query(store, "SELECT item, val FROM sales_a", max_rows=20, doc_ids=[docs["sales_a.csv"]])
            )
            self.assertEqual(scoped_ok.get("rows"), [{"item": "alpha", "val": 10}])
            scoped_denied = _json.loads(
                execute_table_query(store, "SELECT item, val FROM sales_b", max_rows=20, doc_ids=[docs["sales_a.csv"]])
            )
            self.assertIn("error", scoped_denied)

            agent = RagAgent(
                RagConfig(config_file=cfg_file, index_dir=idx_dir, logs_dir=root / "logs"),
                store,
                FakeEmbedder(),
                FakeReranker(),
                _CapturingGeneralProvider(),
            )
            out_scope_msg, _ = agent._execute_tool(
                "read_surrounding_context",
                {"doc_id": docs["sales_b.csv"], "chunk_index": 0},
                seen_keys=set(),
                collected_chunks=[],
                doc_ids=[docs["sales_a.csv"]],
            )
            self.assertIn("outside the selected document scope", out_scope_msg.lower())
            store.close()

            (idx_dir / "vault_meta.json").write_text(
                _json.dumps({"initialized": True, "locked": True, "sealed_files": ["chats.db", "default/store.db"]}),
                encoding="utf-8",
            )
            (idx_dir / "chats.db.nlsv").write_bytes(b"sealed")
            (idx_dir / "default").mkdir(parents=True, exist_ok=True)
            (idx_dir / "default" / "store.db.nlsv").write_bytes(b"sealed")
            with patch.dict(
                _os.environ,
                {
                    "RAG_DISABLE_WATCHER": "1",
                    "RAG_CONFIG_FILE": str(cfg_file),
                    "RAG_INDEX_DIR": str(idx_dir),
                    "RAG_LOGS_DIR": str(root / "logs"),
                    "NULLIS_DISABLE_PRO_PLUGIN": "1",
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: _CapturingGeneralProvider(),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    geo_locked = client.post("/api/onboarding/geo-samples")
                    self.assertEqual(geo_locked.status_code, 423)

            # 3. OpenAICompatibleProvider retries on 422/500 template errors & maps 'system role' with tools to ToolUnsupportedError
            def handler(request: httpx.Request) -> httpx.Response:
                body = _json.loads(request.content.decode("utf-8"))
                roles = [m["role"] for m in body["messages"]]
                if body.get("tools"):
                    return httpx.Response(500, json={"error": {"message": "System role not supported"}})
                if "system" in roles:
                    return httpx.Response(422, json={"error": {"message": "chat template error: system role disallowed"}})
                return httpx.Response(200, json={"choices": [{"message": {"content": "422 retry ok"}}]})

            compat = OpenAICompatibleProvider(base_url="http://127.0.0.1:53628/v1", transport=httpx.MockTransport(handler))
            try:
                with self.assertRaises(ToolUnsupportedError):
                    compat.chat("strict-mdl", [{"role": "user", "content": "hi"}], tools=[{"type": "function", "function": {"name": "t"}}])
                res = compat.chat("strict-mdl", [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "hi"}], tools=None)
                self.assertEqual(res.content, "422 retry ok")
            finally:
                compat.close()

            # 4. HFLocalProvider vision requires mmproj even when filename has 'VL'
            models_dir = root / "models"
            models_dir.mkdir(exist_ok=True)
            hf = HFLocalProvider(models_dir=models_dir)
            self.assertFalse(hf.get_capabilities("Qwen2.5-VL-7B-Q4_K_M.gguf").vision)

            # 5. refresh_catalog_from_url preserves apex_presets and start_runtime_install deduplicates 'extracting'
            def cat_handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    json={
                        "schema_version": 2,
                        "models": [
                            {
                                "id": "qwen3-4b",
                                "name": "Qwen 3 4B",
                                "repo_id": "Qwen/Qwen3-4B-GGUF",
                                "filename": "Qwen3-4B-Q4_K_M.gguf",
                            }
                        ],
                    },
                )

            real_httpx_client = httpx.Client
            with patch("rag_agent.model_hub.httpx.Client", lambda **kw: real_httpx_client(transport=httpx.MockTransport(cat_handler))):
                refresh_catalog_from_url(models_dir, "https://example.org/catalog.json")
            payload = load_models_catalog_payload(models_dir)
            self.assertTrue(len(payload.get("apex_presets", [])) >= 1)

            dl = HFDownloadManager()
            gate = threading.Event()
            with patch.object(dl, "_run_runtime_install", side_effect=lambda jid, *a, **kw: gate.wait(2.0)):
                j1 = dl.start_runtime_install(root / "rt")
                dl._update_job(j1["job_id"], status="extracting")
                j2 = dl.start_runtime_install(root / "rt")
                self.assertEqual(j1["job_id"], j2["job_id"])
                gate.set()
                time.sleep(0.05)

        # 6. Frontend v0.2.6 bugfix markers
        ui_dir = ROOT / "src" / "rag_agent" / "ui"
        chat_js = (ui_dir / "views" / "chat.js").read_text(encoding="utf-8")
        geo_js = (ui_dir / "views" / "geo.js").read_text(encoding="utf-8")
        api_js = (ui_dir / "core" / "api.js").read_text(encoding="utf-8")
        css = (ui_dir / "app.css").read_text(encoding="utf-8")

        self.assertIn("_activePopoverCtx = { btn, fname, page, src, msgId, msgSources }", chat_js)
        self.assertIn("wasAttachedOnCancel", chat_js)
        self.assertIn("settingsRes.value?.effective", geo_js)
        self.assertIn('lines[i].trim().startsWith("|")', api_js)
        base_bento_idx = css.index(".starter-bento {\n  display: grid;")
        mobile_bento_idx = css.index(".empty-state .starter-bento,")
        self.assertLess(base_bento_idx, mobile_bento_idx)


if __name__ == "__main__":
    unittest.main()
