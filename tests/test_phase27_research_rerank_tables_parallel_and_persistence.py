"""Phase 27 tests: ONNX web reranking, table-preserving extraction, parallel gather, freshness & persistent Evidence Locker."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.agent import RagAgent  # noqa: E402
from rag_agent.chat_store import ChatStore  # noqa: E402
from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.providers.base import ChatResponse, ModelCapabilities, StreamChunk  # noqa: E402
from rag_agent.research import (  # noqa: E402
    ResearchPlan,
    _compress_web_finding,
    _freshness_adjustment,
    cancel_research_run,
    clear_research_run,
    register_research_run,
    rerank_web_hits,
    run_research_stream,
)
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from rag_agent.tools_extra import (  # noqa: E402
    _search_arxiv_api,
    _search_github_repos,
    _search_hn_algolia,
    enrich_web_results,
    extract_html_published_date,
    fetch_web_page_with_meta,
    parse_rss_xml,
)
from test_phase9 import FakeEmbedder  # noqa: E402


class _KeywordScoringReranker:
    """Deterministic reranker scoring candidates by keyword match without ONNX downloads."""

    def __init__(self, weights: dict[str, float] | None = None, *, fail: bool = False) -> None:
        self.weights = weights or {}
        self.fail = fail
        self.calls: list[tuple[str, int]] = []

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        if self.fail:
            raise RuntimeError("reranker unavailable")
        self.calls.append((query, len(candidates)))
        scored: list[dict] = []
        for idx, cand in enumerate(candidates):
            txt = str(cand.get("contextual_text") or "").lower()
            score = 0.45
            for kw, val in self.weights.items():
                if kw.lower() in txt:
                    score = val
                    break
            item = dict(cand)
            item["rerank_score"] = round(score, 4)
            scored.append(item)
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k]


class _Phase27Provider:
    name = "fake-phase27"

    def __init__(self, _config=None) -> None:
        self.seen_streams: list[list[dict]] = []

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        return ChatResponse(content="{}", thinking="")

    def stream_chat(self, model: str, messages: list[dict], **kwargs):
        self.seen_streams.append([dict(m) for m in messages])
        yield StreamChunk(kind="token", text="## Executive Summary\n\nVerified parallel research report.")


class Phase27ResearchQualityAndPersistenceTests(unittest.TestCase):
    def test_rerank_web_hits_and_freshness_boost(self) -> None:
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
                reranker = _KeywordScoringReranker({"winner_keyword": 0.94, "equal_topic": 0.80})
                agent = RagAgent(cfg, store, FakeEmbedder(), reranker, _Phase27Provider())

                hits = [
                    {
                        "title": "Old Stale Entry",
                        "url": "https://example.org/old",
                        "domain": "example.org",
                        "snippet": "equal_topic specs from years ago",
                        "published_at": "2020-02-01",
                    },
                    {
                        "title": "Fresh Tie Entry",
                        "url": "https://example.org/fresh",
                        "domain": "example.org",
                        "snippet": "equal_topic pricing update",
                        "published_at": "2026-11-20",
                    },
                    {
                        "title": "Best Match",
                        "url": "https://example.org/winner",
                        "domain": "example.org",
                        "snippet": "winner_keyword comprehensive analysis",
                        "published_at": "2026-10-15",
                    },
                ]
                ranked = rerank_web_hits(
                    agent,
                    "latest 2026 GPU benchmarks",
                    hits,
                    top_k=3,
                    today=date(2026, 12, 6),
                )
                self.assertEqual([h["url"] for h in ranked], [
                    "https://example.org/winner",
                    "https://example.org/fresh",
                    "https://example.org/old",
                ])
                self.assertAlmostEqual(ranked[0]["rerank_score"], 0.94, places=4)
                self.assertGreater(
                    _freshness_adjustment("2026-11-20", query_wants_fresh=True, today=date(2026, 12, 6)),
                    0.0,
                )
                self.assertLess(
                    _freshness_adjustment("2020-02-01", query_wants_fresh=True, today=date(2026, 12, 6)),
                    0.0,
                )

                # Graceful fallback if reranker raises
                bad_agent = RagAgent(cfg, store, FakeEmbedder(), _KeywordScoringReranker(fail=True), _Phase27Provider())
                fallback = rerank_web_hits(bad_agent, "test", hits, top_k=2)
                self.assertEqual(len(fallback), 2)
                self.assertEqual(fallback[0]["url"], "https://example.org/old")
            finally:
                store.close()

    def test_table_preserving_extraction_and_connector_dates(self) -> None:
        html_doc = """<!doctype html>
        <html>
          <head>
            <meta property="article:published_time" content="2026-11-28T10:15:00Z">
            <script>window.__secret = "noise_script";</script>
          </head>
          <body>
            <nav>Home | Pricing | Login</nav>
            <article>
              <h1>Desktop GPU Comparison</h1>
              <p>Below are verified local inference numbers across mid-range cards for 2026 workloads.</p>
              <table>
                <tr><th>GPU</th><th>VRAM</th><th>Price USD</th></tr>
                <tr><td>RTX 5070 Ti</td><td>16 GB</td><td>$749</td></tr>
                <tr><td>RX 9070 XT</td><td>16 GB</td><td>$599</td></tr>
              </table>
              <p>Both cards run quantized 8B models comfortably inside 16 GB VRAM.</p>
            </article>
          </body>
        </html>"""

        def _handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"Content-Type": "text/html"}, text=html_doc)

        transport = httpx.MockTransport(_handler)
        meta = fetch_web_page_with_meta("https://93.184.216.34/gpu-table", transport=transport)
        self.assertEqual(meta["published_at"], "2026-11-28")
        self.assertIn("| GPU | VRAM | Price USD |", meta["text"])
        self.assertIn("| --- | --- | --- |", meta["text"])
        self.assertIn("| RTX 5070 Ti | 16 GB | $749 |", meta["text"])
        self.assertNotIn("noise_script", meta["text"])
        self.assertNotIn("Login", meta["text"])

        # JSON-LD & <time> date extraction fallbacks
        self.assertEqual(
            extract_html_published_date('<script type="application/ld+json">{"datePublished":"2026-09-14"}</script>'),
            "2026-09-14",
        )
        self.assertEqual(
            extract_html_published_date('<html><body><time datetime="2025-07-04T09:00:00Z">July 4</time></body></html>'),
            "2025-07-04",
        )

        # enrich_web_results populates excerpt and published_at
        enriched = enrich_web_results(
            [{"title": "GPU Table", "url": "https://93.184.216.34/gpu-table", "domain": "example.org", "snippet": "Specs"}],
            max_pages=1,
            transport=transport,
        )
        self.assertEqual(enriched[0].get("published_at"), "2026-11-28")
        self.assertIn("| RTX 5070 Ti | 16 GB | $749 |", enriched[0].get("excerpt", ""))

        # RSS, HN, arXiv, GitHub all emit normalized YYYY-MM-DD published_at
        rss_xml = """<rss version="2.0"><channel><item>
          <title>Local AI Update</title>
          <link>https://example.org/post</link>
          <description>Release notes</description>
          <pubDate>Tue, 01 Dec 2026 12:00:00 GMT</pubDate>
        </item></channel></rss>"""
        rss_hits = parse_rss_xml(rss_xml, max_results=3)
        self.assertEqual(rss_hits[0].get("published_at"), "2026-12-01")

        def _conn_handler(req: httpx.Request) -> httpx.Response:
            u = str(req.url)
            if "hn.algolia.com" in u:
                return httpx.Response(200, json={"hits": [{"objectID": "1", "title": "HN", "url": "https://example.org/hn", "created_at": "2026-11-12T10:00:00Z"}]})
            if "export.arxiv.org" in u:
                return httpx.Response(200, text='<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>https://arxiv.org/abs/2601.00001</id><published>2026-01-09T00:00:00Z</published><title>Paper</title><summary>Abstract</summary></entry></feed>')
            return httpx.Response(200, json={"items": [{"full_name": "a/b", "html_url": "https://github.com/a/b", "updated_at": "2026-12-03T05:00:00Z"}]})

        with httpx.Client(transport=httpx.MockTransport(_conn_handler)) as client:
            self.assertEqual(_search_hn_algolia(client, "q")[0].get("published_at"), "2026-11-12")
            self.assertEqual(_search_arxiv_api(client, "q")[0].get("published_at"), "2026-01-09")
            self.assertEqual(_search_github_repos(client, "q")[0].get("published_at"), "2026-12-03")

    def test_parallel_phase_a_gather_order_and_cancellation(self) -> None:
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
                reranker = _KeywordScoringReranker({"best_hit": 0.91})
                provider = _Phase27Provider()
                agent = RagAgent(cfg, store, FakeEmbedder(), reranker, provider)
                plan = ResearchPlan.from_dict(
                    {
                        "topic": "Parallel local LLM review",
                        "depth": "standard",
                        "uses_web": True,
                        "uses_local_docs": False,
                        "sub_questions": [
                            {"id": "sq_1", "question": "First query", "source_type": "web"},
                            {"id": "sq_2", "question": "Second query", "source_type": "web"},
                            {"id": "sq_3", "question": "Third query", "source_type": "web"},
                        ],
                    }
                )

                active_lock = threading.Lock()
                active_now = 0
                max_active = 0
                barrier = threading.Barrier(3, timeout=2.0)

                def _slow_search(q: str, max_results: int = 6):
                    nonlocal active_now, max_active
                    with active_lock:
                        active_now += 1
                        if active_now > max_active:
                            max_active = active_now
                    try:
                        barrier.wait()
                    finally:
                        with active_lock:
                            active_now -= 1
                    return [
                        {
                            "title": f"Noise {q}",
                            "url": f"https://example.org/noise/{q.replace(' ', '_')}",
                            "domain": "example.org",
                            "snippet": "low signal",
                            "published_at": "2023-01-01",
                            "skip_enrich": "1",
                        },
                        {
                            "title": f"Winner {q}",
                            "url": f"https://example.org/win/{q.replace(' ', '_')}",
                            "domain": "example.org",
                            "snippet": "best_hit verified",
                            "published_at": "2026-11-30",
                            "skip_enrich": "1",
                        },
                    ]

                with patch("rag_agent.research.search_research_web", side_effect=_slow_search):
                    events = list(
                        run_research_stream(
                            agent,
                            "Parallel local LLM review",
                            plan,
                            run_id="run_par_ok",
                            max_web_workers=3,
                        )
                    )
                # Barrier(3) only completes without BrokenBarrierError when all 3 sub-questions run concurrently
                self.assertEqual(max_active, 3)

                done_ev = [e for e in events if e["type"] == "done"][-1]
                done_findings = done_ev["findings"]
                self.assertEqual([f["sub_id"] for f in done_findings], ["sq_1", "sq_2", "sq_3"])
                # Best hit reranked to rank 1 with score + date preserved in compressed finding
                first_hit = done_findings[0]["web_hits"][0]
                self.assertIn("/win/", first_hit["url"])
                self.assertAlmostEqual(first_hit["rerank_score"], 0.91, places=4)
                compressed = _compress_web_finding(plan.sub_questions[0], done_findings[0]["web_hits"])
                self.assertIn("2026-11-30", compressed)
                self.assertIn("score: 0.91", compressed)

                # Parallel cancellation skips synthesis cleanly
                run_c = "run_par_cancel"
                ev_c = register_research_run(run_c)
                lock = threading.Lock()
                seen_c: list[str] = []

                def _cancel_first(q: str, max_results: int = 6):
                    with lock:
                        seen_c.append(q)
                        if len(seen_c) == 1:
                            cancel_research_run(run_c)
                    return [
                        {
                            "title": q,
                            "url": f"https://example.org/{len(seen_c)}",
                            "domain": "example.org",
                            "snippet": "S",
                            "skip_enrich": "1",
                        }
                    ]

                try:
                    with patch("rag_agent.research.search_research_web", side_effect=_cancel_first):
                        c_events = list(
                            run_research_stream(
                                agent,
                                "Parallel local LLM review",
                                plan,
                                cancel_event=ev_c,
                                run_id=run_c,
                                max_web_workers=2,
                            )
                        )
                finally:
                    clear_research_run(run_c)
                self.assertTrue(any(e["type"] == "stopped" for e in c_events))
                self.assertFalse(any(e["type"] == "done" for e in c_events))
            finally:
                store.close()

    def test_persistent_research_meta_http_thread_and_chat_js_clean(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_path = root / "config.json"
            rt = ServerRuntime(
                config_path=cfg_path,
                embedder_factory=FakeEmbedder,
                reranker_factory=lambda _c: _KeywordScoringReranker({"verified_top": 0.92}),
                provider_factory=_Phase27Provider,
            )
            with patch.dict(os.environ, {"RAG_DISABLE_POLICY_DISCOVERY": "1"}):
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    plan_payload = {
                        "plan_id": "pl_persist_1",
                        "topic": "Persistent Evidence Test",
                        "objective": "Verify evidence persistence across reloads",
                        "output_format": "Structured Report",
                        "depth": "standard",
                        "uses_web": True,
                        "uses_local_docs": False,
                        "sub_questions": [
                            {"id": "sq_1", "question": "Check evidence persistence", "source_type": "web", "enabled": True}
                        ],
                    }

                    def _fake_search(q: str, max_results: int = 6):
                        return [
                            {
                                "title": "Persisted Web Source",
                                "url": "https://example.org/persisted",
                                "domain": "example.org",
                                "snippet": "verified_top snippet",
                                "excerpt": "| ColA | ColB |\n| --- | --- |\n| 1 | 2 |",
                                "published_at": "2026-12-01",
                                "skip_enrich": "1",
                            }
                        ]

                    with patch("rag_agent.research.search_web", side_effect=_fake_search):
                        res = client.post(
                            "/api/research/stream",
                            json={
                                "question": "Persistent Evidence Test",
                                "plan": plan_payload,
                                "web_search": True,
                                "workspace": "default",
                            },
                        )
                    self.assertEqual(res.status_code, 200)
                    thread_id = ""
                    for block in res.text.split("\n\n"):
                        if block.startswith("event: done\n"):
                            for ln in block.splitlines():
                                if ln.startswith("data: "):
                                    done_data = json.loads(ln[6:])
                                    thread_id = done_data["thread_id"]
                    self.assertTrue(thread_id)

                    # Re-fetch via HTTP GET /api/threads/{thread_id}
                    t_resp = client.get(f"/api/threads/{thread_id}")
                    self.assertEqual(t_resp.status_code, 200)
                    t_json = t_resp.json()
                    assistant_msgs = [m for m in t_json["messages"] if m["role"] == "assistant"]
                    self.assertEqual(len(assistant_msgs), 1)
                    rm = assistant_msgs[0].get("research_meta") or {}
                    self.assertEqual(rm.get("topic"), "Persistent Evidence Test")
                    self.assertEqual(len(rm.get("findings") or []), 1)
                    saved_hit = rm["findings"][0]["web_hits"][0]
                    self.assertEqual(saved_hit["url"], "https://example.org/persisted")
                    self.assertEqual(saved_hit.get("published_at"), "2026-12-01")
                    self.assertIn("| ColA | ColB |", saved_hit.get("excerpt", ""))
                    self.assertEqual(len(rm.get("followups") or []), 3)

            # Verify direct ChatStore reopen retains research_meta across restart
            cfg = rt.load_config()
            cs = rt.open_chat_store(cfg)
            try:
                loaded = cs.get_thread(thread_id)
                self.assertIsNotNone(loaded)
                a_msgs = [m for m in loaded["messages"] if m["role"] == "assistant"]
                self.assertEqual(a_msgs[0]["research_meta"]["findings"][0]["sub_id"], "sq_1")
            finally:
                cs.close()

        # Verify chat.js has zero ctx.* leak outside executeResearchPlan/renderResearchPlanCard and exposes UI markers
        chat_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "chat.js").read_text(encoding="utf-8")
        app_css = (ROOT / "src" / "rag_agent" / "ui" / "app.css").read_text(encoding="utf-8")
        send_chat_idx = chat_js.find("export async function sendChat")
        if send_chat_idx == -1:
            send_chat_idx = chat_js.find("async function sendChat")
        self.assertGreater(send_chat_idx, 0)
        send_chat_tail = chat_js[send_chat_idx:]
        self.assertNotIn("ctx.", send_chat_tail)
        self.assertIn("_formatFreshnessHtml", chat_js)
        self.assertIn("ev-score", chat_js)
        self.assertIn("m.research_meta", chat_js)
        self.assertIn(".ev-fresh-recent", app_css)


if __name__ == "__main__":
    unittest.main()
