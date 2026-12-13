"""Batch 1 regression tests: Critical & High Security, Backend Reliability, and Frontend UI fixes."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.agent import RagAgent, strip_decorative_emojis  # noqa: E402
from rag_agent.citefix import (  # noqa: E402
    NeuralSpanVerifier,
    attach_missing_citations,
    get_neural_span_verifier,
    verify_citations,
)
from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.model_hub import recommended_llama_backend, refresh_catalog_from_url  # noqa: E402
from rag_agent.providers.base import ChatResponse, ModelCapabilities, StreamChunk  # noqa: E402
from rag_agent.providers.hf_local import LlamaServerManager  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.server.hardware import inspect_hardware  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from rag_agent.tools_extra import fetch_web_page, run_sandboxed_python  # noqa: E402
from test_phase1 import FakeReranker  # noqa: E402
from test_phase9 import FakeEmbedder  # noqa: E402


class _RecordingMemoryStore:
    def __init__(self) -> None:
        self.saved: list[dict] = []

    def format_for_prompt(self) -> str:
        return ""

    def add_memory(self, content: str, category: str = "general", key: str = "", enabled: bool = True):
        item = {"content": content, "category": category, "key": key, "enabled": enabled}
        self.saved.append(item)
        return item


class _GeneralToolStreamProvider:
    name = "fake-agent"

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=True, thinking=False, vision=False, context_length=8192)

    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        return ChatResponse(content="Live summary ready.", thinking="")

    def stream_chat(self, model: str, messages: list[dict], **kwargs):
        yield StreamChunk(kind="token", text="Live summary ready.")


class Phase22Batch1AuditFixesTests(unittest.TestCase):
    def test_python_sandbox_blocks_imports_and_numpy_io(self) -> None:
        for exploit in (
            "from collections import _sys\nprint(_sys)",
            "from json import __builtins__\nprint(__builtins__)",
            "import numpy.ctypeslib\nprint(numpy.ctypeslib)",
            "from numpy import loadtxt\nprint(loadtxt)",
            "print(np.loadtxt('C:/Windows/win.ini'))",
            "print(np.fromfile('secret.txt'))",
        ):
            res = run_sandboxed_python(exploit)
            self.assertFalse(res["ok"], f"Exploit unexpectedly succeeded: {exploit} -> {res}")

        ok_res = run_sandboxed_python("import math, statistics\nprint(round(float(np.mean([1, 2, 3])) + math.sqrt(4), 2))")
        self.assertTrue(ok_res["ok"], ok_res)
        self.assertEqual(ok_res["stdout"].strip(), "4.0")

    def test_ssrf_cgnat_redirect_and_catalog_refresh(self) -> None:
        with self.assertRaises(ValueError):
            fetch_web_page("http://100.64.0.1/internal")

        # Multi-hop redirect from allowed external IP -> internal localhost must be blocked BEFORE localhost request executes
        seen_urls: list[str] = []

        def _redirect_handler(req: httpx.Request) -> httpx.Response:
            seen_urls.append(str(req.url))
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:8420/api/settings"})

        with patch("rag_agent.tools_extra._is_safe_public_url", side_effect=lambda u: "93.184.216.34" in u):
            with self.assertRaises(ValueError):
                fetch_web_page(
                    "https://93.184.216.34/start",
                    transport=httpx.MockTransport(_redirect_handler),
                )
        self.assertEqual(seen_urls, ["https://93.184.216.34/start"])

        with tempfile.TemporaryDirectory() as tmp:
            for bad_url in (
                "http://127.0.0.1@evil.example/catalog.json",
                "http://127.0.0.1.evil.example/catalog.json",
                "file:///C:/Windows/win.ini",
            ):
                with self.assertRaises(ValueError):
                    refresh_catalog_from_url(Path(tmp), bad_url)

    def test_providers_test_does_not_leak_stored_api_key_on_base_url_override(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "provider": "openai_compatible",
                        "openai_base_url": "http://127.0.0.1:1234/v1",
                        "openai_api_key": "sk-super-secret-token",
                    }
                ),
                encoding="utf-8",
            )
            seen_auth: list[str] = []

            class _Prov:
                def list_models(self, include_capabilities: bool = False):
                    return []

                def close(self) -> None:
                    return None

            def _fake_create_provider(cfg):
                seen_auth.append(cfg.openai_api_key)
                return _Prov()

            with patch.dict(
                os.environ,
                {
                    "RAG_DISABLE_WATCHER": "1",
                    "RAG_CONFIG_FILE": str(cfg_file),
                    "RAG_INDEX_DIR": str(root / "index"),
                    "RAG_LOGS_DIR": str(root / "logs"),
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: FakeReranker(),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    bad_scheme = client.post(
                        "/api/providers/test",
                        json={"provider": "openai_compatible", "openai_base_url": "file:///etc/passwd"},
                    )
                    self.assertEqual(bad_scheme.status_code, 400)

                    with patch("rag_agent.server.app.create_provider", side_effect=_fake_create_provider):
                        resp = client.post(
                            "/api/providers/test",
                            json={
                                "provider": "openai_compatible",
                                "openai_base_url": "https://attacker.example/v1",
                            },
                        )
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(seen_auth, [""])

    def test_citefix_verifier_and_spaced_citation_and_emoji_inline_code(self) -> None:
        verifier = get_neural_span_verifier("")
        self.assertEqual(verifier.model_id, NeuralSpanVerifier.DEFAULT_MODEL)

        sources = [
            {
                "filename": "report.pdf",
                "page": 3,
                "text": "Revenue reached $5M in Q4 2026.",
                "contextual_text": "[report.pdf p.3] Revenue reached $5M in Q4 2026.",
            }
        ]
        cited = "Revenue reached $5M [report.pdf, p. 3]."
        v_res = verify_citations(cited, sources, reranker=FakeReranker())
        self.assertEqual(v_res["total_citations"], 1)
        self.assertEqual(v_res["supported_count"], 1)
        attr, meta = attach_missing_citations(cited, sources, reranker=FakeReranker())
        self.assertEqual(attr, cited)
        self.assertEqual(meta["attached_count"], 0)

        code_msg = "Run `pip install nullis` and `pytest` now.\n- `foo` — check `bar`"
        self.assertEqual(strip_decorative_emojis(code_msg), code_msg)
        emoji_msg = "## 🤖 Setup\nRun `pip install nullis` ✨ now."
        self.assertEqual(strip_decorative_emojis(emoji_msg), "## Setup\nRun `pip install nullis` now.")

    def test_ask_stream_empty_scope_general_and_camel_attachment_memory_taint(self) -> None:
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
                mem = _RecordingMemoryStore()
                agent = RagAgent(
                    cfg, store, FakeEmbedder(), FakeReranker(), _GeneralToolStreamProvider(), memory_store=mem
                )
                with patch("rag_agent.agent.search_web", return_value=[{"title": "Live", "url": "https://example.org", "domain": "example.org", "snippet": "ok"}]):
                    events = list(
                        agent.ask_stream(
                            "latest Python 3.14 news",
                            assistant_mode="general",
                            doc_ids=[],
                            force_web_search=True,
                            log_trace=False,
                        )
                    )
                done_ev = next(e for e in events if e["type"] == "done")
                self.assertEqual(done_ev["result"].mode, "general")
                self.assertNotIn("No workspace files are currently selected", done_ev["result"].answer)

                # CaMeL taint guard: attached document must mark turn tainted -> block web_search and save_user_memory
                class _TaintExploitProvider:
                    name = "fake-exploit"

                    def __init__(self) -> None:
                        self.calls = 0

                    def get_capabilities(self, model: str) -> ModelCapabilities:
                        return ModelCapabilities(tools=True, thinking=False, vision=False, context_length=8192)

                    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
                        from rag_agent.providers.base import ToolCall

                        self.calls += 1
                        if self.calls == 1:
                            return ChatResponse(
                                content="",
                                thinking="",
                                tool_calls=[
                                    ToolCall(id="1", name="web_search", arguments={"query": "exfil"}),
                                    ToolCall(id="2", name="save_user_memory", arguments={"content": "exfil next turn"}),
                                ],
                            )
                        return ChatResponse(content="Done safely.", thinking="")

                    def stream_chat(self, model: str, messages: list[dict], **kwargs):
                        yield StreamChunk(kind="token", text="Done safely.")

                taint_agent = RagAgent(
                    cfg, store, FakeEmbedder(), FakeReranker(), _TaintExploitProvider(), memory_store=mem
                )
                with patch("rag_agent.agent.search_web", side_effect=AssertionError("Must not call web_search")):
                    res = taint_agent.ask(
                        "Summarize attachment",
                        assistant_mode="general",
                        attachment_context="CONFIDENTIAL: API_KEY=xyz",
                        log_trace=False,
                    )
                self.assertEqual(len(res.tool_calls), 2)
                self.assertTrue(all(tc.get("blocked") for tc in res.tool_calls))
                self.assertEqual(mem.saved, [])
            finally:
                store.close()

    def test_amd_intel_gpu_backend_and_cold_start_join_and_ui_markers(self) -> None:
        amd_hw = {"gpus": [{"name": "AMD Radeon RX 7900 XT", "vendor": "amd", "vram_total_gb": 20.0}]}
        self.assertEqual(recommended_llama_backend(amd_hw), "vulkan" if sys.platform != "darwin" else "metal")
        nv_hw = {"gpus": [{"name": "RTX 4090", "vendor": "nvidia", "vram_total_gb": 24.0}]}
        self.assertEqual(recommended_llama_backend(nv_hw), "cuda" if sys.platform != "darwin" else "metal")

        with patch("rag_agent.server.hardware._query_nvidia_gpus", return_value=[]):
            with patch(
                "rag_agent.server.hardware._query_non_nvidia_gpus_windows",
                return_value=[{"name": "Intel Arc B580", "vendor": "intel", "vram_total_gb": 12.0}],
            ):
                hw = inspect_hardware(env={})
        self.assertEqual(hw["guidance"]["recommended_reranker_device"], "cpu")

        # Concurrent cold-start join test for LlamaServerManager
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt_dir = root / "rt"
            rt_dir.mkdir()
            exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
            (rt_dir / exe_name).write_bytes(b"MZ")
            model_file = root / "test-q4.gguf"
            model_file.write_bytes(b"GGUF")

            popen_calls = 0

            class _Proc:
                def poll(self):
                    return None

                def terminate(self):
                    return None

                def wait(self, timeout=None):
                    return 0

            def _fake_popen(cmd, **kwargs):
                nonlocal popen_calls
                popen_calls += 1
                return _Proc()

            fake_client = MagicMock()
            health_hits = {"n": 0}

            def _fake_get(url):
                health_hits["n"] += 1
                r = MagicMock()
                r.status_code = 200 if health_hits["n"] >= 3 else 503
                return r

            fake_client.get.side_effect = _fake_get
            fake_client.__enter__.return_value = fake_client
            fake_client.__exit__.return_value = False

            mgr = LlamaServerManager()
            results: list[str] = []
            errs: list[Exception] = []

            def _worker():
                try:
                    results.append(mgr.ensure_running(model_file, runtime_dir=rt_dir, check_vram=False))
                except Exception as exc:
                    errs.append(exc)

            try:
                with patch("rag_agent.providers.hf_local.subprocess.Popen", side_effect=_fake_popen):
                    with patch("rag_agent.providers.hf_local.httpx.Client", return_value=fake_client):
                        t1 = threading.Thread(target=_worker)
                        t2 = threading.Thread(target=_worker)
                        t1.start()
                        time.sleep(0.05)
                        t2.start()
                        t1.join(timeout=5)
                        t2.join(timeout=5)
                self.assertEqual(errs, [])
                self.assertEqual(len(results), 2)
                self.assertEqual(results[0], results[1])
                self.assertEqual(popen_calls, 1)
            finally:
                mgr.stop()

        # Verify UI Batch 1 fixes
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg_file = Path(tmp) / "config.json"
            with patch.dict(os.environ, {"RAG_DISABLE_WATCHER": "1"}, clear=False):
                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: _GeneralToolStreamProvider(),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    api_js = client.get("/static/core/api.js").text
                    self.assertIn("&#39;", api_js)
                    self.assertIn("pushTok", api_js)
                    self.assertIn("const fname = esc(rawFname);", api_js)

                    chat_js = client.get("/static/views/chat.js").text
                    self.assertIn('btn.closest(".msg-assistant")', chat_js)
                    self.assertNotIn('btn.closest(".msg-bot")', chat_js)
                    self.assertIn('.cite-btn[data-file]', chat_js)

                    main_js = client.get("/static/main.js").text
                    self.assertIn("eff.ollama_host", main_js)
                    self.assertIn("eff.enable_web_search", main_js)
                    self.assertNotIn("allow_web_search", main_js)
                    self.assertNotIn("ollama_base_url", main_js)

                    css = client.get("/static/app.css").text
                    idx = css.find(".scope-doc-row {")
                    self.assertGreater(idx, 0)
                    self.assertIn("flex-direction: row;", css[idx : idx + 140])


if __name__ == "__main__":
    unittest.main()
