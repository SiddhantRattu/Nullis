"""Tests for Phase 24: Deep Research Mode (Plan -> Approve -> Web+Local + Instant Cancel) and Minimalist UI."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.agent import RagAgent  # noqa: E402
from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.ingestion import sync_paths  # noqa: E402
from rag_agent.providers.base import ChatResponse, ModelCapabilities, StreamChunk  # noqa: E402
from rag_agent.research import (  # noqa: E402
    ResearchPlan,
    cancel_research_run,
    clear_research_run,
    generate_research_plan,
    register_research_run,
    run_research_stream,
)
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from test_phase1 import FakeReranker  # noqa: E402
from test_phase9 import FakeEmbedder  # noqa: E402


class _ResearchFakeProvider:
    name = "fake-research"

    def __init__(
        self,
        *,
        plan_json: str = "",
        report_chunks: list[str] | None = None,
        on_chunk_yielded: Any = None,
    ) -> None:
        self.plan_json = plan_json or json.dumps(
            {
                "objective": "Compare options using live web specs and local notes.",
                "output_format": "Structured Report",
                "sub_questions": [
                    {"question": "Latest GPU benchmarks and pricing", "source_type": "web"},
                    {"question": "Current retail availability", "source_type": "web"},
                    {"question": "Budget constraints in internal notes", "source_type": "local"},
                ],
            }
        )
        self.report_chunks = list(
            report_chunks or ["## Executive Summary\n\n", "Verified price is $749 [Guide](https://example.org/gpu)."]
        )
        self.on_chunk_yielded = on_chunk_yielded
        self.seen_chat_calls: list[list[dict]] = []
        self.seen_stream_calls: list[list[dict]] = []

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        self.seen_chat_calls.append([dict(m) for m in messages])
        return ChatResponse(content=self.plan_json, thinking="")

    def stream_chat(self, model: str, messages: list[dict], **kwargs):
        self.seen_stream_calls.append([dict(m) for m in messages])
        for idx, tok in enumerate(self.report_chunks):
            yield StreamChunk(kind="token", text=tok)
            if callable(self.on_chunk_yielded):
                self.on_chunk_yielded(idx, tok)


class Phase24DeepResearchAndMinimalUiTests(unittest.TestCase):
    def test_plan_generation_fallback_and_privacy_isolation(self) -> None:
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
                doc_file = root / "secret_budget.md"
                doc_file.write_text(
                    "# Budget\n\nCONFIDENTIAL_PROJECT_FALCON budget limit is $750 maximum.",
                    encoding="utf-8",
                )
                sync_paths([doc_file], store, FakeEmbedder(), cfg)
                # 1. Valid JSON planner + privacy: private text NOT sent to planner or web search
                p_valid = _ResearchFakeProvider()
                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), p_valid)
                plan = generate_research_plan(
                    agent,
                    "Compare RTX 5070 Ti options",
                    depth="standard",
                    uses_web=True,
                    doc_names=["secret_budget.md"],
                    attached_names=["attachment_notes.txt"],
                )
                self.assertEqual(plan.depth, "standard")
                self.assertGreaterEqual(len(plan.sub_questions), 3)
                planner_prompt = p_valid.seen_chat_calls[0][-1]["content"]
                self.assertIn("secret_budget.md", planner_prompt)
                self.assertNotIn("CONFIDENTIAL_PROJECT_FALCON", planner_prompt)

                # 2. Malformed JSON fallback + offline uses_web=False forces local steps
                p_bad = _ResearchFakeProvider(plan_json="not valid json at all")
                agent_bad = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), p_bad)
                plan_off = generate_research_plan(
                    agent_bad,
                    "Review internal limits",
                    depth="deep",
                    uses_web=False,
                    doc_names=["secret_budget.md"],
                )
                self.assertEqual(plan_off.depth, "deep")
                self.assertTrue(plan_off.sub_questions)
                self.assertTrue(all(sq.source_type != "web" for sq in plan_off.sub_questions))

                # 3. Privacy isolation during run_research_stream: attached secret NEVER leaks into web_queries
                web_queries: list[str] = []

                def _fake_search(q: str, max_results: int = 5):
                    web_queries.append(q)
                    return [
                        {
                            "title": "GPU Benchmarks",
                            "url": "https://example.org/gpu",
                            "domain": "example.org",
                            "snippet": "MSRP $749, strong 1440p performance.",
                        }
                    ]

                with patch("rag_agent.research.search_web", side_effect=_fake_search):
                    events = list(
                        run_research_stream(
                            agent,
                            "Compare RTX 5070 Ti against our budget",
                            plan,
                            attachment_context="SECRET_ATTACHMENT_TOKEN_999",
                            run_id="run_iso_test",
                        )
                    )
                self.assertEqual(len(web_queries), 2)
                for wq in web_queries:
                    self.assertNotIn("CONFIDENTIAL_PROJECT_FALCON", wq)
                    self.assertNotIn("SECRET_ATTACHMENT_TOKEN_999", wq)
                done_ev = [e for e in events if e["type"] == "done"][-1]
                res = done_ev["result"]
                self.assertEqual(res.mode, "research")
                self.assertTrue(res.web_sources)
                self.assertTrue(res.retrieved_chunks)
                # Synthesis receives BOTH web sources and private doc chunks locally
                synth_user_msg = p_valid.seen_stream_calls[-1][-1]["content"]
                self.assertIn("CONFIDENTIAL_PROJECT_FALCON", synth_user_msg)
                self.assertIn("SECRET_ATTACHMENT_TOKEN_999", synth_user_msg)
                self.assertIn("https://example.org/gpu", synth_user_msg)
            finally:
                store.close()

    def test_instant_cancellation_during_web_and_token_streaming(self) -> None:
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

                # Case A: cancel after first web sub-question -> remaining web/local steps skipped
                run_a = "run_cancel_web"
                ev_a = register_research_run(run_a)
                called_queries: list[str] = []

                def _search_and_cancel(q: str, max_results: int = 5):
                    called_queries.append(q)
                    cancel_research_run(run_a)
                    return [
                        {
                            "title": "Result 1",
                            "url": "https://example.org/1",
                            "domain": "example.org",
                            "snippet": "Snippet 1",
                        }
                    ]

                plan_a = ResearchPlan.from_dict(
                    {
                        "topic": "GPU research",
                        "uses_web": True,
                        "uses_local_docs": True,
                        "sub_questions": [
                            {"id": "sq_1", "question": "Query one", "source_type": "web", "enabled": True},
                            {"id": "sq_2", "question": "Query two", "source_type": "web", "enabled": True},
                            {"id": "sq_3", "question": "Local query", "source_type": "local", "enabled": True},
                        ],
                    }
                )
                provider_a = _ResearchFakeProvider()
                agent_a = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), provider_a)
                try:
                    with patch("rag_agent.research.search_web", side_effect=_search_and_cancel):
                        events_a = list(
                            run_research_stream(
                                agent_a,
                                "GPU research",
                                plan_a,
                                cancel_event=ev_a,
                                run_id=run_a,
                            )
                        )
                finally:
                    clear_research_run(run_a)

                self.assertEqual(called_queries, ["Query one"])
                self.assertTrue(any(e["type"] == "stopped" for e in events_a))
                self.assertFalse(any(e["type"] == "done" for e in events_a))
                self.assertEqual(provider_a.seen_stream_calls, [])

                # Case B: cancel mid-token stream -> yields partial answer inside stopped event
                run_b = "run_cancel_tok"
                ev_b = register_research_run(run_b)

                def _cancel_after_first_token(idx: int, _tok: str) -> None:
                    if idx == 0:
                        cancel_research_run(run_b)

                provider_b = _ResearchFakeProvider(
                    report_chunks=["## Part 1\n\n", "Should not stream", " third token"],
                    on_chunk_yielded=_cancel_after_first_token,
                )
                agent_b = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), provider_b)
                plan_b = ResearchPlan.from_dict(
                    {
                        "topic": "GPU research",
                        "uses_web": True,
                        "sub_questions": [{"id": "sq_1", "question": "Only step", "source_type": "web"}],
                    }
                )
                try:
                    with patch(
                        "rag_agent.research.search_web",
                        return_value=[{"title": "R", "url": "https://example.org/r", "domain": "example.org", "snippet": "S"}],
                    ):
                        events_b = list(
                            run_research_stream(
                                agent_b,
                                "GPU research",
                                plan_b,
                                cancel_event=ev_b,
                                run_id=run_b,
                            )
                        )
                finally:
                    clear_research_run(run_b)

                tokens_out = [e["text"] for e in events_b if e["type"] == "token"]
                self.assertEqual(tokens_out, ["## Part 1\n\n"])
                stopped_b = [e for e in events_b if e["type"] == "stopped"][-1]
                self.assertIn("## Part 1", stopped_b["answer"])
            finally:
                store.close()

    def test_http_research_endpoints_policy_cancel_and_minimal_ui_markers(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            cfg_file.write_text("{}", encoding="utf-8")

            provider = _ResearchFakeProvider()
            with patch.dict(
                os.environ,
                {
                    "RAG_DISABLE_WATCHER": "1",
                    "RAG_CONFIG_FILE": str(cfg_file),
                    "RAG_INDEX_DIR": str(idx_dir),
                    "RAG_LOGS_DIR": str(root / "logs"),
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: provider,
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    # 1. Plan endpoint
                    r_plan = client.post(
                        "/api/research/plan",
                        json={"question": "Research RTX 5070 Ti", "depth": "standard", "web_search": True},
                    )
                    self.assertEqual(r_plan.status_code, 200, r_plan.text)
                    plan_data = r_plan.json()["plan"]
                    self.assertEqual(plan_data["depth"], "standard")
                    self.assertTrue(plan_data["sub_questions"])

                    # 2. Stream endpoint persists report + web_sources in ChatStore
                    web_hits = [
                        {
                            "title": "RTX 5070 Ti Spec Sheet",
                            "url": "https://example.org/5070ti",
                            "domain": "example.org",
                            "snippet": "16 GB GDDR7 at $749.",
                        }
                    ]
                    with patch("rag_agent.research.search_web", return_value=web_hits):
                        r_stream = client.post(
                            "/api/research/stream",
                            json={
                                "question": "Research RTX 5070 Ti",
                                "plan": plan_data,
                                "run_id": "http_run_1",
                                "web_search": True,
                            },
                        )
                    self.assertEqual(r_stream.status_code, 200, r_stream.text)
                    self.assertIn("event: done", r_stream.text)
                    done_json = {}
                    for line in r_stream.text.splitlines():
                        if line.startswith("data:") and '"thread_id"' in line and '"mode": "research"' in line:
                            done_json = json.loads(line[5:].strip())
                    tid = done_json["thread_id"]
                    self.assertEqual(done_json["mode"], "research")
                    self.assertTrue(done_json["web_sources"])

                    r_thread = client.get(f"/api/threads/{tid}")
                    self.assertEqual(r_thread.status_code, 200)
                    msgs = r_thread.json()["messages"]
                    self.assertEqual(msgs[-1]["mode"], "research")
                    self.assertEqual(msgs[-1]["web_sources"][0]["url"], "https://example.org/5070ti")

                    # 3. Summarize gathered findings endpoint path skips extra user message duplication
                    r_sum = client.post(
                        "/api/research/stream",
                        json={
                            "question": "Research RTX 5070 Ti",
                            "thread_id": tid,
                            "plan": plan_data,
                            "findings": [
                                {
                                    "sub_id": "sq_1",
                                    "question": "Specs",
                                    "source_type": "web",
                                    "summary_text": "Summarized cached finding.",
                                    "web_hits": web_hits,
                                    "doc_hits": [],
                                }
                            ],
                        },
                    )
                    self.assertEqual(r_sum.status_code, 200, r_sum.text)
                    self.assertIn("event: done", r_sum.text)

                    # 4. Cancel endpoint works for both active and missing runs
                    ev_manual = register_research_run("active_cancel_123")
                    try:
                        r_cancel = client.post("/api/research/active_cancel_123/cancel")
                        self.assertEqual(r_cancel.status_code, 200)
                        self.assertTrue(r_cancel.json()["cancelled"])
                        self.assertTrue(ev_manual.is_set())
                    finally:
                        clear_research_run("active_cancel_123")

                    r_cancel_miss = client.post("/api/research/unknown_run/cancel")
                    self.assertEqual(r_cancel_miss.status_code, 200)
                    self.assertFalse(r_cancel_miss.json()["cancelled"])

        chat_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "chat.js").read_text(encoding="utf-8")
        css = (ROOT / "src" / "rag_agent" / "ui" / "app.css").read_text(encoding="utf-8")

        for marker in (
            "btn-mode-picker",
            'data-assistant-mode="rag"',
            'data-assistant-mode="general"',
            'data-assistant-mode="analyst"',
            'data-assistant-mode="research"',
            "composer-depth-pill",
            "research-plan-card",
            "/api/research/plan",
            "/api/research/stream",
            "btn-summarize-findings",
        ):
            self.assertIn(marker, chat_js)

        for css_marker in (
            ".mode-picker-menu",
            ".composer-toggle-pill",
            ".composer-web-pill.is-active",
            "left: 50%;",
            ".research-plan-card",
            ".research-activity-card",
        ):
            self.assertIn(css_marker, css)
        for forbidden_blue in ("#38bdf8", "#0284c7", "#6366f1", "#4f46e5"):
            self.assertNotIn(forbidden_blue, css.lower())


if __name__ == "__main__":
    unittest.main()
