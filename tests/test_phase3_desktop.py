"""Tests for Phase 3/6 modular Windows Desktop UI, system tray icon, and CLI."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from rag_agent.desktop import create_tray_image, resolve_app_icon_path
from rag_agent.server import ServerRuntime, create_app
from test_phase1 import FakeEmbedder, FakeProvider, FakeReranker


class TestPhase3Desktop(unittest.TestCase):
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

        self.rt = ServerRuntime(
            config_path=Path(os.environ["RAG_CONFIG_FILE"]),
            embedder_factory=lambda _cfg: FakeEmbedder(dim=4),
            reranker_factory=lambda _cfg: FakeReranker(),
            provider_factory=lambda _cfg: FakeProvider(tools_supported=False),
        )
        self.app = create_app(runtime=self.rt, enable_watcher=False)

    def tearDown(self) -> None:
        for key, val in self.old_env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        self.tmp.cleanup()

    def test_ui_routes_served(self) -> None:
        with TestClient(self.app) as client:
            r_root = client.get("/")
            self.assertEqual(r_root.status_code, 200)
            self.assertIn("text/html", r_root.headers.get("content-type", ""))
            self.assertIn("/static/main.js", r_root.text)
            self.assertIn("/static/favicon.svg", r_root.text)
            self.assertIn("cmd-palette", r_root.text)
            self.assertIn('data-theme-mode="auto"', r_root.text)
            self.assertIn('data-theme-mode="light"', r_root.text)
            self.assertIn('data-theme-mode="dark"', r_root.text)

            r_css = client.get("/static/app.css")
            self.assertEqual(r_css.status_code, 200)
            self.assertIn("--accent", r_css.text)
            self.assertIn('[data-theme="dark"]', r_css.text)
            self.assertIn('[data-theme="light"]', r_css.text)
            for blue_hex in ("#38bdf8", "#0284c7", "#6366f1", "#4f46e5"):
                self.assertNotIn(blue_hex, r_css.text.lower())

            for static_path in (
                "/static/main.js",
                "/static/favicon.svg",
                "/static/core/registry.js",
                "/static/core/api.js",
                "/static/core/charts.js",
                "/static/core/icons.js",
                "/static/views/chat.js",
                "/static/views/knowledge.js",
                "/static/views/extract.js",
                "/static/views/finetune.js",
                "/static/views/enterprise.js",
                "/static/views/settings.js",
                "/static/views/benchmarks.js",
            ):
                resp = client.get(static_path)
                self.assertEqual(resp.status_code, 200, f"Failed serving {static_path}")
                # Guard against Python keyword-only `*` syntax accidentally pasted into JS
                self.assertNotIn(", *,", resp.text, f"Invalid Python `*` syntax in {static_path}")

            r_chat = client.get("/static/views/chat.js")
            self.assertIn("/api/chat/stream", r_chat.text)

    def test_tray_icon_and_desktop_imports(self) -> None:
        img = create_tray_image()
        self.assertEqual(img.size, (64, 64))
        self.assertEqual(img.mode, "RGBA")
        icon_path = resolve_app_icon_path()
        self.assertIsNotNone(icon_path)
        self.assertTrue(icon_path.is_file())

        headless_linux = (
            sys.platform.startswith("linux")
            and not os.environ.get("DISPLAY")
            and not os.environ.get("WAYLAND_DISPLAY")
        )
        if headless_linux:
            self.assertIsNotNone(importlib.util.find_spec("pystray"))
            self.assertIsNotNone(importlib.util.find_spec("webview"))
        else:
            import pystray  # noqa: F401
            import webview  # noqa: F401

        proc = subprocess.run(
            [sys.executable, "-m", "rag_agent", "desktop", "--help"],
            capture_output=True,
            text=True,
            env={**os.environ, "NO_COLOR": "1", "TERM": "dumb"},
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        clean_stdout = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", proc.stdout)
        self.assertIn("--browser", clean_stdout)


if __name__ == "__main__":
    unittest.main()
