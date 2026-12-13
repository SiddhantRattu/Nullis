"""Tests for Phase 25: Research Connectors (HN, arXiv, GitHub), Deep Reflection, and Files-vs-Web Delta."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx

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
    register_research_run,
    run_research_stream,
)
from rag_agent.store import HybridStore  # noqa: E402
from rag_agent.tools_extra import (  # noqa: E402
    _search_arxiv_api,
    _search_github_repos,
    _search_hn_algolia,
    search_research_web,
)
from test_phase1 import FakeReranker  # noqa: E402
from test_phase9 import FakeEmbedder  # noqa: E402


class _Phase25Provider:
    name = "fake-phase25"

    def __init__(self, *, gap_json: str = "") -> None:
        self.gap_json = gap_json or json.dumps(
            {
                "follow_up_queries": [
                    "RTX 5070 Ti 2026 MSRP and real retail pricing",
                    "RTX 5070 Ti power draw and thermal benchmark",
                ]
            }
        )
        self.seen_chat_calls: list[list[dict]] = []
        self.seen_stream_calls: list[list[dict]] = []

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        self.seen_chat_calls.append([dict(m) for m in messages])
        return ChatResponse(content=self.gap_json, thinking="")

    def stream_chat(self, model: str, messages: list[dict], **kwargs):
        self.seen_stream_calls.append([dict(m) for m in messages])
        yield StreamChunk(kind="token", text="## Executive Summary\n\nComplete analysis.")


class Phase25ResearchConnectorsAndReflectionTests(unittest.TestCase):
    def test_hn_arxiv_github_connectors_and_intent_routing(self) -> None:
        arxiv_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<feed xmlns="http://www.w3.org/2005/Atom">'
            "<entry>"
            "<id>https://arxiv.org/abs/2501.00001</id>"
            "<published>2025-01-02T00:00:00Z</published>"
            "<title>Efficient Sparse Attention in Local Models</title>"
            "<summary>We propose sparse attention reducing VRAM usage by 45% across long contexts.</summary>"
            "<author><name>Alice Researcher</name></author>"
            "<author><name>Bob Scientist</name></author>"
            "</entry></feed>"
        )

        def _connector_handler(req: httpx.Request) -> httpx.Response:
            u = str(req.url)
            if "hn.algolia.com" in u:
                return httpx.Response(
                    200,
                    json={
                        "hits": [
                            {
                                "objectID": "42001",
                                "title": "Show HN: Fast Local RAG Engine",
                                "url": "https://example.org/local-rag",
                                "points": 312,
                                "num_comments": 84,
                                "created_at": "2026-11-12T10:00:00Z",
                            },
                            {
                                "objectID": "42002",
                                "title": "Ask HN: Best local LLM GPU?",
                                "url": "",
                                "story_text": "Comparing 16GB cards for quantized inference.",
                                "points": 95,
                                "num_comments": 41,
                                "created_at": "2026-11-20T12:00:00Z",
                            },
                        ]
                    },
                )
            if "export.arxiv.org" in u:
                return httpx.Response(200, text=arxiv_xml)
            if "api.github.com" in u:
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "full_name": "ggml-org/llama.cpp",
                                "html_url": "https://github.com/ggml-org/llama.cpp",
                                "description": "LLM inference in C/C++",
                                "stargazers_count": 78000,
                                "language": "C++",
                                "updated_at": "2026-12-01T08:00:00Z",
                                "topics": ["llm", "vulkan", "cuda"],
                            }
                        ]
                    },
                )
            return httpx.Response(200, text="<html></html>")

        with httpx.Client(transport=httpx.MockTransport(_connector_handler)) as client:
            hn_hits = _search_hn_algolia(client, "local rag benchmark", 3)
            self.assertEqual(len(hn_hits), 2)
            self.assertIn("312 pts", hn_hits[0]["snippet"])
            self.assertEqual(hn_hits[1]["domain"], "news.ycombinator.com")
            self.assertEqual(hn_hits[1].get("skip_enrich"), "1")

            ax_hits = _search_arxiv_api(client, "sparse attention paper", 3)
            self.assertEqual(len(ax_hits), 1)
            self.assertEqual(ax_hits[0]["domain"], "arxiv.org")
            self.assertIn("45%", ax_hits[0]["excerpt"])
            self.assertIn("Alice Researcher", ax_hits[0]["snippet"])

            gh_hits = _search_github_repos(client, "llama.cpp github", 3)
            self.assertEqual(len(gh_hits), 1)
            self.assertEqual(gh_hits[0]["title"], "ggml-org/llama.cpp")
            self.assertIn("78000 stars", gh_hits[0]["snippet"])
            self.assertIn("vulkan", gh_hits[0]["excerpt"])

        # Graceful HTTP 500 handling
        def _err_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(500)

        with httpx.Client(transport=httpx.MockTransport(_err_handler)) as err_client:
            self.assertEqual(_search_hn_algolia(err_client, "test"), [])
            self.assertEqual(_search_arxiv_api(err_client, "test"), [])
            self.assertEqual(_search_github_repos(err_client, "test"), [])

        # Intent routing in search_research_web
        with patch("rag_agent.tools_extra._search_open_meteo_weather", return_value=[]):
            with patch(
                "rag_agent.tools_extra._search_arxiv_api",
                return_value=[{"title": "Paper", "url": "https://arxiv.org/abs/1", "domain": "arxiv.org", "snippet": "A"}],
            ) as p_ax:
                with patch(
                    "rag_agent.tools_extra._search_github_repos",
                    return_value=[{"title": "Repo", "url": "https://github.com/a/b", "domain": "github.com", "snippet": "G"}],
                ) as p_gh:
                    with patch(
                        "rag_agent.tools_extra._search_hn_algolia",
                        return_value=[{"title": "HN", "url": "https://news.ycombinator.com/item?id=1", "domain": "news.ycombinator.com", "snippet": "H"}],
                    ) as p_hn:
                        with patch(
                            "rag_agent.tools_extra.search_web",
                            return_value=[{"title": "Web", "url": "https://example.org/w", "domain": "example.org", "snippet": "W"}],
                        ):
                            out = search_research_web(
                                "open source python transformer study github comparison",
                                max_results=6,
                            )
        p_ax.assert_called_once()
        p_gh.assert_called_once()
        p_hn.assert_called_once()
        self.assertEqual(len(out), 4)
        self.assertEqual([h["domain"] for h in out], ["arxiv.org", "github.com", "news.ycombinator.com", "example.org"])

    def test_deep_reflection_privacy_cancel_and_files_vs_web_delta(self) -> None:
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
                doc_file = root / "internal_quote.md"
                doc_file.write_text(
                    "# Quote\n\nSECRET_INTERNAL_VENDOR_PRICING: RTX 5070 Ti quoted at $920.",
                    encoding="utf-8",
                )
                sync_paths([doc_file], store, FakeEmbedder(), cfg)

                # 1. Deep mode runs reflection BEFORE local docs and requests Files-vs-Web table
                provider = _Phase25Provider()
                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), provider)
                deep_plan = ResearchPlan.from_dict(
                    {
                        "topic": "RTX 5070 Ti evaluation",
                        "depth": "deep",
                        "uses_web": True,
                        "uses_local_docs": True,
                        "sub_questions": [
                            {"id": "sq_1", "question": "RTX 5070 Ti overview", "source_type": "web"},
                            {"id": "sq_2", "question": "Check internal vendor pricing", "source_type": "local"},
                        ],
                    }
                )
                seen_queries: list[str] = []

                def _fake_search(q: str, max_results: int = 5):
                    seen_queries.append(q)
                    return [
                        {
                            "title": "GPU Market Report",
                            "url": f"https://example.org/{len(seen_queries)}",
                            "domain": "example.org",
                            "snippet": "MSRP $749.",
                        }
                    ]

                with patch("rag_agent.research.search_web", side_effect=_fake_search):
                    events = list(
                        run_research_stream(
                            agent,
                            "Compare RTX 5070 Ti price vs quote",
                            deep_plan,
                            attachment_context="TOP_SECRET_CONTRACT_999",
                            run_id="run_deep_ok",
                        )
                    )

                reflection_findings = [
                    e["finding"] for e in events if e["type"] == "finding" and e["finding"]["source_type"] == "reflection"
                ]
                self.assertEqual(len(reflection_findings), 2)
                self.assertEqual(len(seen_queries), 3)  # 1 initial web + 2 reflection
                # Strictly CaMeL-isolated: reflection prompt & queries NEVER see secret doc/attachment text
                reflection_prompt_txt = json.dumps(provider.seen_chat_calls[0])
                self.assertNotIn("SECRET_INTERNAL_VENDOR_PRICING", reflection_prompt_txt)
                self.assertNotIn("TOP_SECRET_CONTRACT_999", reflection_prompt_txt)
                for q in seen_queries:
                    self.assertNotIn("SECRET_INTERNAL_VENDOR_PRICING", q)
                    self.assertNotIn("TOP_SECRET_CONTRACT_999", q)

                # Synthesis system prompt includes explicit "## Your Files vs. Live Web" delta table rule
                synth_sys = provider.seen_stream_calls[0][0]["content"]
                self.assertIn("Your Files vs. Live Web", synth_sys)
                self.assertIn("In Your Files", synth_sys)

                # 2. Standard mode skips reflection round
                std_plan = ResearchPlan.from_dict(
                    {
                        "topic": "RTX 5070 Ti quick look",
                        "depth": "standard",
                        "uses_web": True,
                        "uses_local_docs": False,
                        "sub_questions": [{"id": "sq_1", "question": "RTX 5070 Ti specs", "source_type": "web"}],
                    }
                )
                provider_std = _Phase25Provider()
                agent_std = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), provider_std)
                with patch("rag_agent.research.search_web", side_effect=_fake_search):
                    std_events = list(
                        run_research_stream(
                            agent_std,
                            "RTX 5070 Ti quick look",
                            std_plan,
                            run_id="run_std_ok",
                        )
                    )
                self.assertFalse(
                    any(e["type"] == "finding" and e["finding"]["source_type"] == "reflection" for e in std_events)
                )
                self.assertNotIn("Your Files vs. Live Web", provider_std.seen_stream_calls[0][0]["content"])

                # 3. Instant cancel mid-reflection stops 2nd gap query and skips Phase B/C
                run_c = "run_cancel_reflect"
                ev_c = register_research_run(run_c)
                c_queries: list[str] = []

                def _cancel_on_first_gap(q: str, max_results: int = 5):
                    c_queries.append(q)
                    if len(c_queries) == 2:
                        cancel_research_run(run_c)
                    return [{"title": "Hit", "url": f"https://example.org/{len(c_queries)}", "domain": "example.org", "snippet": "S"}]

                provider_c = _Phase25Provider()
                agent_c = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), provider_c)
                try:
                    with patch("rag_agent.research.search_web", side_effect=_cancel_on_first_gap):
                        c_events = list(
                            run_research_stream(
                                agent_c,
                                "RTX 5070 Ti evaluation",
                                deep_plan,
                                cancel_event=ev_c,
                                run_id=run_c,
                            )
                        )
                finally:
                    clear_research_run(run_c)

                self.assertEqual(len(c_queries), 2)
                self.assertTrue(any(e["type"] == "stopped" for e in c_events))
                self.assertEqual(provider_c.seen_stream_calls, [])
            finally:
                store.close()

        chat_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "chat.js").read_text(encoding="utf-8")
        self.assertIn("gap-check hits", chat_js)


if __name__ == "__main__":
    unittest.main()
