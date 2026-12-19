"""Tests for General Mode auto-preconfiguration and minimal unslop UI."""

from __future__ import annotations

import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fastapi.testclient import TestClient

from rag_agent.config import GENERAL_MODE_DEFAULTS, build_general_mode_defaults
from rag_agent.server.app import ServerRuntime, create_app


class GeneralModeMinimalUiTests(unittest.TestCase):
    def test_build_general_mode_defaults_excludes_ai_model_keys(self) -> None:
        defaults = build_general_mode_defaults(recommended_num_ctx=12288)
        self.assertEqual(defaults["embed_provider"], "onnx")
        self.assertEqual(defaults["embed_device"], "cpu")
        self.assertEqual(defaults["reranker_device"], "cpu")
        self.assertEqual(defaults["rag_mode"], "auto")
        self.assertTrue(defaults["enable_ocr"])
        self.assertEqual(defaults["ocr_engine"], "rapidocr")
        self.assertTrue(defaults["think"])
        self.assertTrue(defaults["enable_python_tool"])
        self.assertFalse(defaults["enable_web_search"])
        self.assertEqual(defaults["num_ctx"], 12288)

        # Must clamp extreme context sizes safely
        self.assertEqual(build_general_mode_defaults(recommended_num_ctx=65536)["num_ctx"], 16384)
        self.assertEqual(build_general_mode_defaults(recommended_num_ctx=512)["num_ctx"], 4096)

        # AI model / provider selection stays strictly user-controlled
        for model_key in (
            "provider",
            "llm_model",
            "ollama_host",
            "openai_base_url",
            "openai_api_key",
            "magnitude_base_url",
            "magnitude_api_key",
            "hf_token",
        ):
            self.assertNotIn(model_key, GENERAL_MODE_DEFAULTS)
            self.assertNotIn(model_key, defaults)

    def test_general_defaults_endpoint_and_patch_preserve_ai_model(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            cfg_file.write_text(
                '{"provider": "huggingface", "llm_model": "qwen3-4b.gguf", "ui_mode": "developer", "enable_ocr": false, "rag_mode": "direct"}',
                encoding="utf-8",
            )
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
                rt = ServerRuntime(config_path=cfg_file)
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    # 1. overwrite=False fills unset defaults without clobbering existing keys
                    r_soft = client.post("/api/settings/general-defaults", json={"overwrite": False})
                    self.assertEqual(r_soft.status_code, 200, r_soft.text)
                    eff_soft = r_soft.json()["effective"]
                    self.assertEqual(eff_soft["provider"], "huggingface")
                    self.assertEqual(eff_soft["llm_model"], "qwen3-4b.gguf")
                    self.assertEqual(eff_soft["embed_provider"], "onnx")
                    self.assertFalse(eff_soft["enable_ocr"])
                    self.assertEqual(eff_soft["rag_mode"], "direct")

                    # 2. Switching to General Mode with apply_general_defaults=True restores all non-model defaults
                    r_sw = client.patch(
                        "/api/settings",
                        json={"ui_mode": "general", "apply_general_defaults": True},
                    )
                    self.assertEqual(r_sw.status_code, 200, r_sw.text)
                    eff = r_sw.json()["effective"]
                    self.assertEqual(eff["ui_mode"], "general")
                    self.assertEqual(eff["provider"], "huggingface")
                    self.assertEqual(eff["llm_model"], "qwen3-4b.gguf")
                    self.assertEqual(eff["embed_provider"], "onnx")
                    self.assertTrue(eff["enable_ocr"])
                    self.assertEqual(eff["ocr_engine"], "rapidocr")
                    self.assertEqual(eff["rag_mode"], "auto")
                    self.assertTrue(eff["think"])
                    self.assertTrue(eff["enable_python_tool"])
                    self.assertFalse(eff["enable_web_search"])

    def test_minimal_general_mode_ui_and_unslop_craft_invariants(self) -> None:
        ui_dir = ROOT / "src" / "rag_agent" / "ui"
        index_html = (ui_dir / "index.html").read_text(encoding="utf-8")
        app_css = (ui_dir / "app.css").read_text(encoding="utf-8")
        main_js = (ui_dir / "main.js").read_text(encoding="utf-8")
        registry_js = (ui_dir / "core" / "registry.js").read_text(encoding="utf-8")
        settings_js = (ui_dir / "views" / "settings.js").read_text(encoding="utf-8")
        models_js = (ui_dir / "views" / "models.js").read_text(encoding="utf-8")
        kb_js = (ui_dir / "views" / "knowledge.js").read_text(encoding="utf-8")
        extract_js = (ui_dir / "views" / "extract.js").read_text(encoding="utf-8")
        guide_js = (ui_dir / "views" / "guide.js").read_text(encoding="utf-8")
        geo_js = (ui_dir / "views" / "geo.js").read_text(encoding="utf-8")

        # Minimal sidebar chrome in General Mode
        self.assertIn('class="quick-jump-btn dev-only"', index_html)
        self.assertIn('class="airgap-shield dev-only"', index_html)
        self.assertIn('class="ws-badge dev-only"', index_html)
        self.assertIn("isViewInSidebar", registry_js)
        self.assertIn("showWhenGeo", registry_js)
        self.assertIn("hideInGeneralSidebar: true", extract_js)
        self.assertIn("hideInGeneralSidebar: true", guide_js)
        self.assertIn("showWhenGeo: true", geo_js)

        # Auto-preconfiguration hook on startup & mode switch
        self.assertIn("/api/settings/general-defaults", main_js)
        self.assertIn("apply_general_defaults: true", settings_js)
        self.assertIn("configured automatically", settings_js)

        # Minimal General Mode models & files views
        self.assertIn('class="card mt-md dev-only" id="magnitude-connect-card"', models_js)
        self.assertIn('appState.uiMode !== "developer" || $("ingest-ocr").checked', kb_js)
        self.assertIn('class="kb-top-grid"', kb_js)

        # unslop craft invariants in app.css
        self.assertIn("cubic-bezier(0.22, 1, 0.36, 1)", app_css)
        self.assertIsNone(re.search(r"transition:\s*all\b", app_css))
        self.assertIsNone(re.search(r"text-transform:\s*uppercase\b", app_css))
        self.assertIsNone(re.search(r"font-weight:\s*(700|800|900)\b", app_css))


if __name__ == "__main__":
    unittest.main()
