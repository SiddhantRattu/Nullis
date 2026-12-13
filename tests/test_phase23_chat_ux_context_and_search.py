"""Tests for Phase 23: desktop text copy, richer web search, multi-turn chat context, and chat UX."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.agent import (  # noqa: E402
    RagAgent,
    _contextualize_followup_query,
    _needs_live_web_search,
    _pack_history_for_context,
)
from rag_agent.chat_store import ChatStore  # noqa: E402
from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.providers.base import ChatResponse, ModelCapabilities, StreamChunk  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from rag_agent.tools_extra import (  # noqa: E402
    _extract_weather_location,
    _search_open_meteo_weather,
    _search_wikipedia_api,
    enrich_web_results,
    fetch_web_page,
    search_web,
)
from test_phase1 import FakeReranker  # noqa: E402
from test_phase9 import FakeEmbedder  # noqa: E402


class _CapturingGeneralProvider:
    name = "fake-capturing"

    def __init__(self, reply_text: str = "Direct structured answer.") -> None:
        self.reply_text = reply_text
        self.seen_messages: list[list[dict]] = []

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        self.seen_messages.append([dict(m) for m in messages])
        return ChatResponse(content=self.reply_text, thinking="")

    def stream_chat(self, model: str, messages: list[dict], **kwargs):
        self.seen_messages.append([dict(m) for m in messages])
        yield StreamChunk(kind="token", text=self.reply_text)


class Phase23ChatUxContextAndSearchTests(unittest.TestCase):
    def test_copy_text_select_desktop_api_and_css(self) -> None:
        desktop_py = (ROOT / "src" / "rag_agent" / "desktop.py").read_text(encoding="utf-8")
        api_js = (ROOT / "src" / "rag_agent" / "ui" / "core" / "api.js").read_text(encoding="utf-8")
        app_css = (ROOT / "src" / "rag_agent" / "ui" / "app.css").read_text(encoding="utf-8")

        self.assertIn("text_select=True", desktop_py)
        self.assertIn('execCommand("copy")', api_js)
        self.assertIn("setSelectionRange", api_js)
        self.assertIn("user-select: text;", app_css)
        self.assertIn(".answer-body", app_css)

    def test_rich_web_search_main_extraction_wiki_extracts_and_balancing(self) -> None:
        html_page = (
            "<html><head><title>GPU Review</title><script>bad()</script></head>"
            "<body><header>Site Nav Links</header><aside>Sidebar ads here</aside>"
            "<article><h1>RTX 5070 Ti Benchmarks</h1>"
            "<p>" + ("Detailed frame-rate benchmarks and pricing analysis. " * 10) + "</p>"
            "</article><footer>Copyright footer</footer></body></html>"
        )
        t_page = httpx.MockTransport(
            lambda _req: httpx.Response(200, headers={"content-type": "text/html"}, text=html_page)
        )
        with patch("rag_agent.tools_extra._is_safe_public_url", return_value=True):
            extracted = fetch_web_page("https://93.184.216.34/review", transport=t_page)
        self.assertIn("RTX 5070 Ti Benchmarks", extracted)
        self.assertNotIn("Site Nav Links", extracted)
        self.assertNotIn("Sidebar ads here", extracted)

        # Short snippet (<500 chars) still enriched via concurrent enrich_web_results
        hits = [
            {
                "title": f"Review {i}",
                "url": f"https://93.184.216.34/p{i}",
                "domain": "example.org",
                "snippet": "Medium length summary over 220 chars " * 7,  # ~260 chars
            }
            for i in range(4)
        ]
        with patch("rag_agent.tools_extra._is_safe_public_url", return_value=True):
            with patch(
                "rag_agent.tools_extra.fetch_web_page",
                side_effect=lambda url, **_kw: f"Full excerpt for {url}",
            ):
                enriched = enrich_web_results(hits)
        self.assertEqual(enriched[0].get("excerpt"), "Full excerpt for https://93.184.216.34/p0")
        self.assertEqual(enriched[2].get("excerpt"), "Full excerpt for https://93.184.216.34/p2")
        self.assertNotIn("excerpt", enriched[3])

        # Wikipedia API attaches intro extract
        def _wiki_handler(req: httpx.Request) -> httpx.Response:
            qs = dict(req.url.params)
            if qs.get("list") == "search":
                return httpx.Response(
                    200,
                    json={"query": {"search": [{"title": "Prague", "snippet": "Capital of Czechia"}]}},
                )
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "2323": {
                                "title": "Prague",
                                "extract": "Prague is the capital and largest city of the Czech Republic, situated on the Vltava river.",
                            }
                        }
                    }
                },
            )

        with httpx.Client(transport=httpx.MockTransport(_wiki_handler)) as wclient:
            w_hits = _search_wikipedia_api(wclient, "Prague", 2)
        self.assertEqual(len(w_hits), 1)
        self.assertIn("Vltava river", w_hits[0].get("excerpt", ""))
        self.assertIn("Czech Republic", w_hits[0]["snippet"])

        # Balanced search_web mixes Bing News, Wiki, DDG, and Google News instead of Google News starving all slots
        bing_hits = [
            {"title": f"Bing {i}", "url": f"https://pub{i}.example/a", "domain": f"pub{i}.example", "snippet": "Bing snip"}
            for i in range(5)
        ]
        gnews_hits = [
            {"title": f"GNews {i}", "url": f"https://news.google.com/articles/{i}", "domain": "news.google.com", "snippet": "GN"}
            for i in range(6)
        ]
        ddg_hits = [{"title": "DDG", "url": "https://ddg.example/x", "domain": "ddg.example", "snippet": "DDG"}]
        wiki_hits = [{"title": "Wiki", "url": "https://en.wikipedia.org/wiki/Test", "domain": "en.wikipedia.org", "snippet": "Wiki"}]
        with patch("rag_agent.tools_extra._search_open_meteo_weather", return_value=[]):
            with patch("rag_agent.tools_extra._search_bing_news_rss", return_value=bing_hits):
                with patch("rag_agent.tools_extra._search_google_news_rss", return_value=gnews_hits):
                    with patch("rag_agent.tools_extra._search_ddg_instant_answer", return_value=ddg_hits):
                        with patch("rag_agent.tools_extra._search_wikipedia_api", return_value=wiki_hits):
                            mixed = search_web("RTX 5070 Ti specs latest", max_results=6)
        domains = [h["domain"] for h in mixed]
        self.assertEqual(len(mixed), 6)
        self.assertIn("ddg.example", domains)
        self.assertIn("news.google.com", domains)
        self.assertLess(domains.count("news.google.com"), 6)

    def test_followup_contextualization_history_packing_and_web_prompt(self) -> None:
        hist = [
            {"role": "user", "content": "Tell me about the NVIDIA RTX 5070 Ti GPU specs"},
            {"role": "assistant", "content": "The RTX 5070 Ti features 16 GB GDDR7 memory."},
        ]
        ctx_q = _contextualize_followup_query("How much does it cost and how are reviews?", hist)
        self.assertIn("NVIDIA RTX 5070 Ti", ctx_q)
        self.assertIn("cost", ctx_q.lower())
        self.assertTrue(_needs_live_web_search("How are its thermals?", history=hist))

        # History packer retains up to 24 messages while keeping last 6 uncapped (within 3500 chars)
        long_hist = []
        for idx in range(14):
            long_hist.append({"role": "user", "content": f"Question {idx} about topic {idx}"})
            long_hist.append({"role": "assistant", "content": f"Answer {idx}: " + ("detail " * 200)})
        packed = _pack_history_for_context(long_hist, num_ctx=16384)
        self.assertGreater(len(packed), 10)
        self.assertLessEqual(len(packed), 24)
        self.assertIn("Question 13", packed[-2]["content"])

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
                provider = _CapturingGeneralProvider("## RTX 5070 Ti Pricing\n\nMSRP is $749.")
                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), provider)
                seen_queries: list[str] = []

                def _fake_search(q: str, max_results: int = 5):
                    seen_queries.append(q)
                    return [
                        {
                            "title": "RTX 5070 Ti Price Guide",
                            "url": "https://example.org/5070ti",
                            "domain": "example.org",
                            "snippet": "MSRP $749.",
                            "excerpt": "Full benchmark and retail price roundup at $749 MSRP.",
                        }
                    ]

                with patch("rag_agent.agent.search_web", side_effect=_fake_search):
                    res = agent.ask(
                        "What about its price?",
                        history=hist,
                        assistant_mode="general",
                        force_web_search=True,
                        log_trace=False,
                    )
                self.assertTrue(seen_queries)
                self.assertIn("NVIDIA RTX 5070 Ti", seen_queries[0])
                sys_prompt = provider.seen_messages[0][0]["content"]
                user_prompt = provider.seen_messages[0][-1]["content"]
                self.assertIn("Based on live web search", sys_prompt)
                self.assertIn("Full benchmark and retail price roundup", user_prompt)
                self.assertEqual(len(res.web_sources), 1)
            finally:
                store.close()

    def test_thread_persists_web_sources_hydrates_history_and_ui_markers(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            cfg_file.write_text("{}", encoding="utf-8")

            # Verify ChatStore stores and migrates web_sources
            cs = ChatStore(idx_dir / "chat_history.db")
            try:
                t = cs.create_thread(title="Test", workspace="default")
                cs.add_message(
                    t["thread_id"],
                    "assistant",
                    "Hello",
                    web_sources=[{"title": "Doc", "url": "https://example.org", "domain": "example.org", "snippet": "Snip"}],
                )
                loaded = cs.get_thread(t["thread_id"])
                self.assertEqual(len(loaded["messages"][0]["web_sources"]), 1)
                self.assertEqual(loaded["messages"][0]["web_sources"][0]["url"], "https://example.org")
            finally:
                cs.close()

            provider = _CapturingGeneralProvider("## Specs Summary\n\n16 GB GDDR7 at $749.")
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
                    hits = [
                        {
                            "title": "RTX 5070 Ti Official",
                            "url": "https://example.org/5070",
                            "domain": "example.org",
                            "snippet": "16 GB GDDR7 MSRP $749.",
                        }
                    ]
                    with patch("rag_agent.agent.search_web", return_value=hits):
                        r1 = client.post(
                            "/api/chat",
                            json={
                                "question": "Tell me about RTX 5070 Ti specs",
                                "assistant_mode": "general",
                                "web_search": True,
                            },
                        )
                    self.assertEqual(r1.status_code, 200, r1.text)
                    tid = r1.json()["thread_id"]

                    # Turn 2 omits history: server hydrates prior thread messages automatically
                    with patch("rag_agent.agent.search_web", return_value=hits):
                        r2 = client.post(
                            "/api/chat",
                            json={
                                "question": "How much does it cost?",
                                "thread_id": tid,
                                "assistant_mode": "general",
                                "web_search": True,
                            },
                        )
                    self.assertEqual(r2.status_code, 200, r2.text)
                    turn2_msgs = provider.seen_messages[-1]
                    roles = [m["role"] for m in turn2_msgs]
                    self.assertEqual(roles, ["system", "user", "assistant", "user"])
                    self.assertIn("RTX 5070 Ti specs", turn2_msgs[1]["content"])

                    r_thread = client.get(f"/api/threads/{tid}")
                    self.assertEqual(r_thread.status_code, 200)
                    msgs = r_thread.json()["messages"]
                    self.assertEqual(msgs[1]["web_sources"][0]["url"], "https://example.org/5070")

        chat_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "chat.js").read_text(encoding="utf-8")
        for marker in (
            "appState.history.slice(-24)",
            "btn-scroll-bottom",
            "maybeAutoScroll",
            "typing-indicator",
            "btn-copy-user",
            "btn-reuse-user",
            "source-chip-web-rich",
        ):
            self.assertIn(marker, chat_js)

    def test_weather_typos_and_followup_location_extraction(self) -> None:
        self.assertEqual(_extract_weather_location("whats the temerature in prague"), "prague")
        self.assertEqual(
            _extract_weather_location("whats the temerature in prague i want for today?"),
            "prague",
        )
        self.assertEqual(_extract_weather_location("wether in New York right now?"), "New York")
        self.assertEqual(
            _extract_weather_location("forcast for San Francisco tomorrow"),
            "San Francisco",
        )
        self.assertIsNone(_extract_weather_location("whether in Prague or Vienna"))
        self.assertIsNone(_extract_weather_location("what is the CPU temperature limit?"))
        self.assertTrue(_needs_live_web_search("whats the temerature in prague"))

        def _wx_handler(req: httpx.Request) -> httpx.Response:
            url_s = str(req.url)
            if "geocoding-api.open-meteo.com" in url_s:
                if req.url.params.get("name", "").lower() != "prague":
                    return httpx.Response(200, json={"results": []})
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {"name": "Prague", "country": "Czechia", "latitude": 50.088, "longitude": 14.42}
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "timezone_abbreviation": "GMT+1",
                    "current": {
                        "time": "2026-12-06T15:00",
                        "temperature_2m": -2.4,
                        "apparent_temperature": -5.2,
                        "relative_humidity_2m": 91,
                        "weather_code": 3,
                        "wind_speed_10m": 1.1,
                    },
                    "daily": {
                        "temperature_2m_min": [-3.1, -3.0],
                        "temperature_2m_max": [-1.7, 0.1],
                        "precipitation_probability_max": [0, 10],
                    },
                },
            )

        hist = [{"role": "user", "content": "whats the temerature in prague"}]
        followup_q = _contextualize_followup_query("i want for today?", hist)
        self.assertEqual(_extract_weather_location(followup_q), "prague")
        with httpx.Client(transport=httpx.MockTransport(_wx_handler)) as mock_client:
            hits_typo = _search_open_meteo_weather(mock_client, "whats the temerature in prague")
            hits_follow = _search_open_meteo_weather(mock_client, followup_q)
        self.assertEqual(len(hits_typo), 1)
        self.assertEqual(hits_typo[0]["domain"], "open-meteo.com")
        self.assertIn("-2.4°C", hits_typo[0]["snippet"])
        self.assertEqual(len(hits_follow), 1)
        self.assertIn("Prague, Czechia", hits_follow[0]["title"])


if __name__ == "__main__":
    unittest.main()
