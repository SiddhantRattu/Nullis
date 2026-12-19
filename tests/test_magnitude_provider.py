"""Tests for Magnitude external local inference provider, settings/security guards, UI, and docs."""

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

from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.providers import create_provider  # noqa: E402
from rag_agent.providers.openai_compat import OpenAICompatibleProvider  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.settings import load_user_settings, update_user_settings  # noqa: E402
from test_phase1 import FakeEmbedder, FakeReranker  # noqa: E402


class MagnitudeProviderTests(unittest.TestCase):
    def test_settings_coercion_env_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg_file = Path(tmp) / "config.json"
            with self.assertRaises(ValueError):
                update_user_settings({"magnitude_base_url": "ftp://127.0.0.1:10100"}, path=cfg_file)

            update_user_settings(
                {
                    "provider": "magnitude",
                    "magnitude_base_url": "  ",
                    "magnitude_api_key": "net-secret-123",
                },
                path=cfg_file,
            )
            saved = load_user_settings(cfg_file)
            self.assertEqual(saved["provider"], "magnitude")
            self.assertEqual(saved["magnitude_base_url"], "http://127.0.0.1:10100/inference/v1")
            self.assertEqual(saved["magnitude_api_key"], "net-secret-123")

            update_user_settings(
                {"magnitude_base_url": "http://127.0.0.1:10101/inference/v1/"},
                path=cfg_file,
            )
            saved_trimmed = load_user_settings(cfg_file)
            self.assertEqual(saved_trimmed["magnitude_base_url"], "http://127.0.0.1:10101/inference/v1")

            empty_cfg = Path(tmp) / "env_only.json"
            with patch.dict(
                os.environ,
                {
                    "RAG_PROVIDER": "magnitude",
                    "RAG_MAGNITUDE_BASE_URL": "http://127.0.0.1:10999/inference/v1",
                    "RAG_MAGNITUDE_API_KEY": "env-net-key",
                },
                clear=False,
            ):
                cfg = RagConfig.load(config_path=empty_cfg)
                self.assertEqual(cfg.provider, "magnitude")
                self.assertEqual(cfg.magnitude_base_url, "http://127.0.0.1:10999/inference/v1")
                self.assertEqual(cfg.magnitude_api_key, "env-net-key")

    def test_create_provider_and_mocked_list_models(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = RagConfig.load(
                config_path=Path(tmp) / "cfg.json",
                provider="magnitude",
                magnitude_base_url="http://127.0.0.1:10100/inference/v1",
                magnitude_api_key="mag-bearer-xyz",
            )
            prov = create_provider(cfg)
            try:
                self.assertIsInstance(prov, OpenAICompatibleProvider)
                self.assertEqual(prov.name, "magnitude")
                self.assertEqual(prov.base_url, "http://127.0.0.1:10100/inference/v1")
                self.assertEqual(prov.client.headers.get("Authorization"), "Bearer mag-bearer-xyz")
            finally:
                prov.close()

            seen_auth: list[str] = []

            def _handler(request: httpx.Request) -> httpx.Response:
                seen_auth.append(request.headers.get("Authorization", ""))
                self.assertEqual(request.url.path, "/inference/v1/models")
                return httpx.Response(
                    200,
                    json={"object": "list", "data": [{"id": "deepseek-v3-q4"}]},
                )

            mock_prov = OpenAICompatibleProvider(
                base_url="http://127.0.0.1:10100/inference/v1",
                api_key="mag-bearer-xyz",
                transport=httpx.MockTransport(_handler),
                provider_name="magnitude",
            )
            try:
                models = mock_prov.list_models(include_capabilities=False)
                self.assertEqual(len(models), 1)
                self.assertEqual(models[0].name, "deepseek-v3-q4")
                self.assertEqual(models[0].provider, "magnitude")
                self.assertEqual(seen_auth, ["Bearer mag-bearer-xyz"])
            finally:
                mock_prov.close()

    def test_settings_masking_anti_key_leak_and_magnitude_status_endpoint(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "provider": "magnitude",
                        "magnitude_base_url": "http://127.0.0.1:10100/inference/v1",
                        "magnitude_api_key": "mag-super-secret",
                        "index_dir": str(root / "index"),
                        "logs_dir": str(root / "logs"),
                    }
                ),
                encoding="utf-8",
            )
            rt = ServerRuntime(
                config_path=cfg_file,
                embedder_factory=lambda _c: FakeEmbedder(),
                reranker_factory=lambda _c: FakeReranker(),
            )
            app = create_app(runtime=rt, enable_watcher=False)
            with TestClient(app) as client:
                # 1. GET /api/settings masks magnitude_api_key, PATCH with ***set*** preserves it
                resp = client.get("/api/settings")
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json()["effective"]["magnitude_api_key"], "***set***")

                patch_resp = client.patch(
                    "/api/settings",
                    json={"magnitude_api_key": "***set***", "num_ctx": 8192},
                )
                self.assertEqual(patch_resp.status_code, 200)
                self.assertEqual(load_user_settings(cfg_file)["magnitude_api_key"], "mag-super-secret")

                # 2. Invalid magnitude_base_url rejected with HTTP 400
                bad_test = client.post(
                    "/api/providers/test",
                    json={"provider": "magnitude", "magnitude_base_url": "ftp://evil.local/v1"},
                )
                self.assertEqual(bad_test.status_code, 400)

                # 3. Overriding magnitude_base_url without magnitude_api_key does NOT leak stored key
                seen_keys: list[str] = []

                class _DummyProv:
                    def list_models(self, include_capabilities: bool = False):
                        return []

                    def close(self) -> None:
                        return None

                def _capturing_create_provider(cfg: RagConfig):
                    seen_keys.append(cfg.magnitude_api_key)
                    return _DummyProv()

                with patch("rag_agent.server.app.create_provider", side_effect=_capturing_create_provider):
                    res_override = client.post(
                        "/api/providers/test",
                        json={
                            "provider": "magnitude",
                            "magnitude_base_url": "http://127.0.0.1:19999/inference/v1",
                        },
                    )
                    self.assertEqual(res_override.status_code, 200)
                    res_same = client.post(
                        "/api/providers/test",
                        json={
                            "provider": "magnitude",
                            "magnitude_base_url": "http://127.0.0.1:10100/inference/v1",
                        },
                    )
                    self.assertEqual(res_same.status_code, 200)

                self.assertEqual(seen_keys, ["", "mag-super-secret"])

                # 4. GET /api/providers/magnitude/status returns live status when reachable or clean offline status
                class _FakeResp:
                    status_code = 200

                    def raise_for_status(self) -> None:
                        return None

                    def json(self) -> dict:
                        return {"data": [{"id": "qwen3-235b-a22b"}, {"id": "deepseek-r1-70b"}]}

                class _FakeHttpxClient:
                    def __init__(self, *args, **kwargs) -> None:
                        self.kwargs = kwargs

                    def __enter__(self):
                        return self

                    def __exit__(self, *args):
                        return False

                    def get(self, url: str):
                        self.last_url = url
                        return _FakeResp()

                with patch("rag_agent.server.app.httpx.Client", _FakeHttpxClient):
                    ok_status = client.get("/api/providers/magnitude/status")
                    self.assertEqual(ok_status.status_code, 200)
                    payload = ok_status.json()
                    self.assertTrue(payload["ok"])
                    self.assertTrue(payload["active"])
                    self.assertTrue(payload["has_api_key"])
                    self.assertEqual(payload["model_count"], 2)
                    self.assertEqual(payload["models"], ["qwen3-235b-a22b", "deepseek-r1-70b"])

                class _FailHttpxClient(_FakeHttpxClient):
                    def get(self, url: str):
                        raise httpx.ConnectError("connection refused")

                with patch("rag_agent.server.app.httpx.Client", _FailHttpxClient):
                    off_status = client.get("/api/providers/magnitude/status")
                    self.assertEqual(off_status.status_code, 200)
                    off_payload = off_status.json()
                    self.assertFalse(off_payload["ok"])
                    self.assertTrue(off_payload["active"])
                    self.assertEqual(off_payload["model_count"], 0)
                    self.assertIn("refused", off_payload["error"].lower())

    def test_ui_docs_and_in_app_guide_markers_and_invariants(self) -> None:
        models_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "models.js").read_text(encoding="utf-8")
        settings_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "settings.js").read_text(encoding="utf-8")
        guide_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "guide.js").read_text(encoding="utf-8")
        readme_md = (ROOT / "README.md").read_text(encoding="utf-8")
        user_guide_md = (ROOT / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
        notice_txt = (ROOT / "NOTICE").read_text(encoding="utf-8")

        # UI markers in models.js & probe-before-save ordering
        self.assertIn("magnitude-connect-card", models_js)
        self.assertIn("btn-magnitude-connect", models_js)
        self.assertIn("/api/providers/magnitude/status", models_js)
        self.assertNotIn("apex-bridge-card", models_js)
        self.assertNotIn("btn-apex-connect", models_js)
        self.assertNotIn("#3b82f6", models_js)

        connect_idx = models_js.index("magnitude-connect-form")
        probe_idx = models_js.index('"/api/providers/test"', connect_idx)
        save_idx = models_js.index('"/api/settings"', probe_idx)
        self.assertLess(probe_idx, save_idx)

        # UI markers in settings.js
        self.assertIn('<option value="magnitude">', settings_js)
        self.assertIn('name="magnitude_base_url"', settings_js)
        self.assertIn('name="magnitude_api_key"', settings_js)

        # Balanced braces across UI views edited
        for src_text in (models_js, settings_js, guide_js):
            self.assertEqual(src_text.count("{"), src_text.count("}"))

        # Docs & in-app User Guide markers + zero "Nullis Pro" invariant
        self.assertIn("# Nullis User Guide (`v0.2.6`)", user_guide_md)
        for text in (guide_js, readme_md, user_guide_md):
            self.assertIn("Magnitude", text)
            self.assertIn("127.0.0.1:10100/inference/v1", text)
            self.assertNotIn("Nullis Pro", text)
            self.assertNotIn("pro-hub", text)
            self.assertNotIn("Unlock unlimited in Pro", text)
        self.assertIn("magnitudedev/magnitude", notice_txt)


if __name__ == "__main__":
    unittest.main()
