"""Tests for General Chat live web search grounding, emoji stripping, and Markdown/UI upgrades."""

from __future__ import annotations

import json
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

from rag_agent.agent import RagAgent, strip_decorative_emojis  # noqa: E402
from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.providers.base import ChatResponse, ModelCapabilities, StreamChunk  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from rag_agent.tools_extra import (  # noqa: E402
    _extract_weather_location,
    _search_open_meteo_weather,
    fetch_web_page,
    parse_duckduckgo_html,
    parse_duckduckgo_lite_html,
    parse_rss_xml,
)
from test_phase1 import FakeReranker  # noqa: E402
from test_phase9 import FakeEmbedder  # noqa: E402


class _DirectGeneralProvider:
    name = "fake-direct"

    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.seen_messages: list[list[dict]] = []

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        self.seen_messages.append(list(messages))
        return ChatResponse(content=self.reply_text, thinking="")

    def stream_chat(self, model: str, messages: list[dict], **kwargs):
        self.seen_messages.append(list(messages))
        yield StreamChunk(kind="token", text=self.reply_text)


class _AgentGeneralProvider(_DirectGeneralProvider):
    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=True, thinking=False, vision=False, context_length=8192)


class Phase21GeneralWebSearchTests(unittest.TestCase):
    def test_ddg_unwrap_lite_parser_and_ssrf_guard(self) -> None:
        ddg_html = (
            '<div class="result">'
            '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.amazon.com%2Fdp%2FB0TEST123&amp;rut=abc">'
            "Amazon Basics Ergonomic Mesh Chair"
            "</a>"
            '<a class="result__snippet">Adjustable lumbar support and breathable mesh.</a>'
            "</div>"
        )
        hits = parse_duckduckgo_html(ddg_html, max_results=5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["url"], "https://www.amazon.com/dp/B0TEST123")
        self.assertEqual(hits[0]["domain"], "amazon.com")
        self.assertIn("lumbar", hits[0]["snippet"].lower())

        lite_html = (
            '<table><tr><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2F" class="result-link">Python 3 Docs</a></td></tr>'
            '<tr><td class="result-snippet">Official Python documentation.</td></tr></table>'
        )
        lite_hits = parse_duckduckgo_lite_html(lite_html, max_results=5)
        self.assertEqual(len(lite_hits), 1)
        self.assertEqual(lite_hits[0]["url"], "https://docs.python.org/3/")
        self.assertEqual(lite_hits[0]["domain"], "docs.python.org")

        for unsafe_url in (
            "http://127.0.0.1:8080/secret",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "file:///C:/Windows/win.ini",
        ):
            with self.assertRaises(ValueError):
                fetch_web_page(unsafe_url)

        html_page = (
            "<html><head><title>Ergo Mouse</title><script>var secret=1;</script></head>"
            "<body><nav>Menu</nav><main><h1>Ergo Mouse</h1><p>Current price $49.99.</p></main></body></html>"
        )
        transport = httpx.MockTransport(
            lambda _req: httpx.Response(200, headers={"content-type": "text/html"}, text=html_page)
        )
        with patch("rag_agent.tools_extra._is_safe_public_url", return_value=True):
            extracted = fetch_web_page("https://93.184.216.34/ergo-mouse", transport=transport)
        self.assertIn("Current price $49.99", extracted)
        self.assertNotIn("var secret", extracted)

    def test_rss_parser_and_open_meteo_weather(self) -> None:
        rss_xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<rss version="2.0"><channel><title>Search</title>'
            "<item><title>Python &lt;b&gt;3.14&lt;/b&gt; Released</title>"
            "<link>https://www.python.org/downloads/release/python-3140/</link>"
            "<description>Official Python 3.14 release highlights.</description></item>"
            "</channel></rss>"
        )
        rss_hits = parse_rss_xml(rss_xml, max_results=5)
        self.assertEqual(len(rss_hits), 1)
        self.assertEqual(rss_hits[0]["title"], "Python 3.14 Released")
        self.assertEqual(rss_hits[0]["domain"], "python.org")
        self.assertIn("highlights", rss_hits[0]["snippet"].lower())

        self.assertEqual(_extract_weather_location("whats the temperature in prague today?"), "prague")
        self.assertEqual(_extract_weather_location("weather in New York tomorrow"), "New York")
        self.assertEqual(_extract_weather_location("Tokyo weather"), "Tokyo")
        self.assertEqual(_extract_weather_location("forecast for London"), "London")
        self.assertIsNone(_extract_weather_location("what is the CPU temperature limit?"))

        def _wx_handler(req: httpx.Request) -> httpx.Response:
            if "geocoding-api.open-meteo.com" in str(req.url):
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
                        "time": "2026-12-06T13:45",
                        "temperature_2m": 3.5,
                        "apparent_temperature": 0.4,
                        "relative_humidity_2m": 82,
                        "weather_code": 2,
                        "wind_speed_10m": 11.2,
                    },
                    "daily": {
                        "temperature_2m_min": [-1.0, 0.0],
                        "temperature_2m_max": [5.0, 6.0],
                        "precipitation_probability_max": [15, 20],
                    },
                },
            )

        with httpx.Client(transport=httpx.MockTransport(_wx_handler)) as mock_client:
            wx_hits = _search_open_meteo_weather(mock_client, "whats the temperature in prague today?")
        self.assertEqual(len(wx_hits), 1)
        self.assertEqual(wx_hits[0]["domain"], "open-meteo.com")
        self.assertIn("3.5°C", wx_hits[0]["snippet"])
        self.assertIn("Partly cloudy", wx_hits[0]["snippet"])
        self.assertIn("Prague, Czechia", wx_hits[0]["title"])

    def test_strip_decorative_emojis_preserves_code_and_ui_symbols(self) -> None:
        raw = (
            "## 🤖 Amazon Ergo Mouse\n\n"
            "---\n\n"
            "## 📋 Key Specifications\n"
            "- ✨ Optical 2400 DPI sensor ✓\n"
            "- Value A → Value B · ~49 USD\n\n"
            "```python\n"
            'badge = "🤖 keep inside code"\n'
            "```\n\n"
            "Inline code: `✨ exact_token`"
        )
        cleaned = strip_decorative_emojis(raw)
        self.assertIn("## Amazon Ergo Mouse", cleaned)
        self.assertIn("## Key Specifications", cleaned)
        self.assertIn("- Optical 2400 DPI sensor ✓", cleaned)
        self.assertIn("Value A → Value B · ~49 USD", cleaned)
        self.assertIn('badge = "🤖 keep inside code"', cleaned)
        self.assertIn("`✨ exact_token`", cleaned)
        self.assertNotIn("🤖 Amazon", cleaned)
        self.assertNotIn("📋 Key", cleaned)

    def test_general_chat_proactive_web_search_direct_and_agent_and_policy_lock(self) -> None:
        mock_hits = [
            {
                "title": "Amazon Basics Wireless Ergonomic Mouse Review",
                "url": "https://example.org/ergo-mouse",
                "domain": "example.org",
                "snippet": "2400 DPI ergonomic wireless mouse priced at $19.99 in 2026.",
            }
        ]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            store = HybridStore(idx_dir / "default.db")
            try:
                cfg = RagConfig(
                    config_file=cfg_file,
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    enable_web_search=True,
                )
                direct_provider = _DirectGeneralProvider(
                    "## 🤖 Amazon Ergo Mouse\n\n---\n\nCurrent price is $19.99 [Review](https://example.org/ergo-mouse)."
                )
                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), direct_provider)
                with patch("rag_agent.agent.search_web", return_value=mock_hits):
                    res = agent.ask(
                        "What is the latest Amazon Basics ergonomic mouse price and specs?",
                        assistant_mode="general",
                        log_trace=False,
                    )
                self.assertIn("## Amazon Ergo Mouse", res.answer)
                self.assertNotIn("🤖", res.answer)
                self.assertEqual(len(res.web_sources), 1)
                self.assertEqual(res.web_sources[0]["url"], "https://example.org/ergo-mouse")
                sys_msg = direct_provider.seen_messages[0][0]["content"]
                user_msg = direct_provider.seen_messages[0][-1]["content"]
                self.assertIn("Current date:", sys_msg)
                self.assertIn("Do not use emojis", sys_msg)
                self.assertIn("[LIVE WEB SEARCH RESULTS", user_msg)
                self.assertIn("https://example.org/ergo-mouse", user_msg)

                agent_provider = _AgentGeneralProvider(
                    "📋 Specs: 2400 DPI wireless [Review](https://example.org/ergo-mouse)."
                )
                agent2 = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), agent_provider)
                with patch("rag_agent.agent.search_web", return_value=mock_hits):
                    res2 = agent2.ask(
                        "Search Amazon ergonomic mouse specs",
                        assistant_mode="general",
                        force_web_search=True,
                        log_trace=False,
                    )
                self.assertEqual(res2.answer, "Specs: 2400 DPI wireless [Review](https://example.org/ergo-mouse).")
                self.assertEqual(len(res2.web_sources), 1)
                self.assertTrue(any(s.get("id") == "web_search" for s in res2.progress_steps))
            finally:
                store.close()

            # Policy lock check + HTTP /api/chat & /api/chat/stream & UI markers
            policy_path = cfg_file.parent / "policy.json"
            cfg_file.write_text("{}", encoding="utf-8")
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
                    provider_factory=lambda _c: _AgentGeneralProvider(
                        "## 🤖 Latest News\n\nSummary with no emoji left."
                    ),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    # Without lock: per-turn web_search=True returns web_sources
                    with patch("rag_agent.agent.search_web", return_value=mock_hits):
                        r_chat = client.post(
                            "/api/chat",
                            json={
                                "question": "latest mouse specs",
                                "assistant_mode": "general",
                                "web_search": True,
                            },
                        )
                    self.assertEqual(r_chat.status_code, 200, r_chat.text)
                    data = r_chat.json()
                    self.assertIn("## Latest News", data["answer"])
                    self.assertNotIn("🤖", data["answer"])
                    self.assertEqual(len(data["web_sources"]), 1)

                    with patch("rag_agent.agent.search_web", return_value=mock_hits):
                        r_stream = client.post(
                            "/api/chat/stream",
                            json={
                                "question": "tell me about Python decorators",
                                "assistant_mode": "general",
                                "web_search": True,
                            },
                        )
                    self.assertEqual(r_stream.status_code, 200)
                    done_lines = [
                        line[5:].strip()
                        for line in r_stream.text.splitlines()
                        if line.startswith("data:") and '"web_sources"' in line
                    ]
                    self.assertTrue(done_lines)
                    done_payload = json.loads(done_lines[-1])
                    self.assertEqual(len(done_payload["web_sources"]), 1)
                    self.assertNotIn("🤖", done_payload["answer"])

                    # Lock enable_web_search=False via sibling policy.json
                    class _FakePolicyPlugin:
                        def get_policy_overrides(self, config=None):
                            if policy_path.is_file():
                                return json.loads(policy_path.read_text(encoding="utf-8"))
                            return {}

                    policy_path.write_text(
                        json.dumps({"locked_settings": {"enable_web_search": False}}),
                        encoding="utf-8",
                    )
                    with patch("rag_agent.plugins.get_pro_plugin", return_value=_FakePolicyPlugin()):
                        r_health = client.get("/api/health")
                        self.assertEqual(r_health.status_code, 200)
                        self.assertTrue(r_health.json()["web_search_locked"])
                        self.assertFalse(r_health.json()["enable_web_search"])

                        with patch("rag_agent.agent.search_web", side_effect=AssertionError("Must not call web_search when locked")):
                            r_locked_chat = client.post(
                                "/api/chat",
                                json={
                                    "question": "latest news today",
                                    "assistant_mode": "general",
                                    "web_search": True,
                                },
                            )
                        self.assertEqual(r_locked_chat.status_code, 200)
                        self.assertEqual(r_locked_chat.json()["web_sources"], [])

                    # Verify UI assets
                    api_js = client.get("/static/core/api.js").text
                    self.assertIn('<hr class="md-hr">', api_js)
                    self.assertIn('class="md-link"', api_js)
                    self.assertIn("cite-web", api_js)

                    chat_js = client.get("/static/views/chat.js").text
                    self.assertIn("chat-web-search-check", chat_js)
                    self.assertIn("web_search: webSearchOn", chat_js)
                    self.assertIn("source-chip-web", chat_js)

                    css_resp = client.get("/static/app.css")
                    self.assertEqual(css_resp.headers.get("cache-control"), "no-cache, must-revalidate")
                    css = css_resp.text
                    self.assertIn(".md-hr", css)
                    self.assertIn(".composer-web-pill.is-active", css)
                    self.assertIn("flex-direction: row;", css)
                    for forbidden in ("#38bdf8", "#0284c7", "#6366f1", "#4f46e5", "#3b82f6"):
                        self.assertNotIn(forbidden, css.lower())


if __name__ == "__main__":
    unittest.main()
