"""Wave 1 Phase 2 tests: Warm Editorial theme & 3-column Proof Studio UI."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from test_phase1 import FakeReranker  # noqa: E402
from test_phase9 import FakeEmbedder  # noqa: E402


class _NoopProvider:
    name = "fake"

    def list_models(self, include_capabilities: bool = False):
        return []

    def close(self) -> None:
        return None


class Wave1Phase2StudioTests(unittest.TestCase):
    def test_warm_editorial_theme_and_proof_studio_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            with patch.dict(os.environ, {"RAG_DISABLE_WATCHER": "1"}, clear=False):
                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: _NoopProvider(),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    r_css = client.get("/static/app.css")
                    self.assertEqual(r_css.status_code, 200)
                    css = r_css.text
                    css_low = css.lower()

                    self.assertIn("#faf9f5", css_low)
                    self.assertIn("#141413", css_low)
                    self.assertIn("--amber:", css_low)
                    self.assertIn("@view-transition", css_low)
                    for marker in (
                        ".left-rail-tabs",
                        ".scope-doc-row",
                        ".cite-popover",
                        ".progress-steps-box",
                        ".abstention-box",
                        ".drawer-tabs",
                        ".studio-panel",
                        ".msg-sources-strip",
                        ".source-chip",
                    ):
                        self.assertIn(marker, css)
                    for forbidden in ("#38bdf8", "#0284c7", "#6366f1", "#4f46e5"):
                        self.assertNotIn(forbidden, css_low)

                    r_chat = client.get("/static/views/chat.js")
                    self.assertEqual(r_chat.status_code, 200)
                    chat_js = r_chat.text
                    for marker in (
                        "doc_ids",
                        "if (_selectedDocIds.size === 0) return [];",
                        "citation-popover",
                        "Wrong Source",
                        "progress-steps-box",
                        "abstention-box",
                        "studio-panel",
                        "btn-rerun-scoped",
                        "openDrawerForCitation",
                        "exportActiveThread",
                        "renderBottomSourceChips",
                        "msg-sources-strip",
                    ):
                        self.assertIn(marker, chat_js)

                    r_api = client.get("/static/core/api.js")
                    self.assertEqual(r_api.status_code, 200)
                    self.assertIn('data-file="${fname}" data-page="${page}"', r_api.text)
                    self.assertIn("_formatCiteChipLabel", r_api.text)


if __name__ == "__main__":
    unittest.main()
