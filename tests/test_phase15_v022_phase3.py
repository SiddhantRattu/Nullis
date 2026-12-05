"""Phase 15 tests: Open-core separation boundary for Nullis Pro Reconcile & Diff."""

from __future__ import annotations

import importlib.util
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
from test_phase9 import FakeEmbedder, FakeProvider, FakeReranker  # noqa: E402


class Phase15OpenCoreReconcileBoundaryTests(unittest.TestCase):
    def test_reconcile_and_diff_live_only_in_nullis_pro(self) -> None:
        self.assertIsNone(importlib.util.find_spec("rag_agent.reconcile"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(
                os.environ,
                {
                    "RAG_INDEX_DIR": str(root / "index"),
                    "RAG_LOGS_DIR": str(root / "logs"),
                    "RAG_CONFIG_FILE": str(root / "config.json"),
                    "NULLIS_DISABLE_PRO_PLUGIN": "1",
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=root / "config.json",
                    embedder_factory=FakeEmbedder,
                    reranker_factory=FakeReranker,
                    provider_factory=FakeProvider,
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    self.assertEqual(client.get("/static/views/reconcile.js").status_code, 404)
                    self.assertEqual(
                        client.post("/api/reconcile/ledger", json={"workspace": "default"}).status_code,
                        404,
                    )
                    self.assertEqual(
                        client.post("/api/reconcile/clause-diff", json={"workspace": "default"}).status_code,
                        404,
                    )
                    self.assertEqual(
                        client.post("/api/pro/reconcile/ledger", json={"workspace": "default"}).status_code,
                        404,
                    )

                    main_js = client.get("/static/main.js")
                    self.assertEqual(main_js.status_code, 200)
                    self.assertNotIn("registerReconcileView", main_js.text)


if __name__ == "__main__":
    unittest.main()
