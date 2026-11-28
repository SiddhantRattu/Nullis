"""Tests for Phase 4 onboarding API and Phase 5 GitHub repository assets."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from rag_agent.server import ServerRuntime, create_app
from test_phase1 import FakeEmbedder, FakeProvider, FakeReranker

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPhase4OnboardingAndRepo(unittest.TestCase):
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

    def test_onboarding_status_and_init_samples(self) -> None:
        with TestClient(self.app) as client:
            r1 = client.get("/api/onboarding")
            self.assertEqual(r1.status_code, 200)
            ob1 = r1.json()
            self.assertTrue(ob1["provider_ok"])
            self.assertFalse(ob1["has_documents"])
            self.assertEqual(ob1["doc_count"], 0)
            self.assertIn("needs_onboarding", ob1)
            self.assertIn("has_llm_model", ob1)
            self.assertIn("has_embed_model", ob1)

            r_init = client.post("/api/onboarding/init-samples")
            self.assertEqual(r_init.status_code, 200)
            init_data = r_init.json()
            self.assertTrue(init_data["ok"])
            self.assertEqual(init_data["sync"]["indexed"], 2)

            r2 = client.get("/api/onboarding")
            self.assertEqual(r2.status_code, 200)
            self.assertTrue(r2.json()["has_documents"])
            self.assertEqual(r2.json()["doc_count"], 2)

            # pull-model should reject non-ollama providers cleanly
            client.patch("/api/settings", json={"provider": "openai_compatible"})
            r_pull = client.post(
                "/api/onboarding/pull-model", json={"model": "qwen3.5:4b"}
            )
            self.assertEqual(r_pull.status_code, 400)

    def test_github_repo_files_and_valid_workflows(self) -> None:
        required = [
            ".gitignore",
            "LICENSE",
            "CONTRIBUTING.md",
            "CHANGELOG.md",
            "README.md",
            "launch_app.ps1",
            "docs/USER_GUIDE.md",
            "docs/ARCHITECTURE.md",
            "scripts/install_windows.ps1",
            "scripts/build_release.ps1",
            ".github/workflows/ci.yml",
            ".github/workflows/release.yml",
            ".github/ISSUE_TEMPLATE/bug_report.md",
            ".github/ISSUE_TEMPLATE/feature_request.md",
        ]
        for rel in required:
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing required project file: {rel}")

        for wf in (".github/workflows/ci.yml", ".github/workflows/release.yml"):
            parsed = yaml.safe_load((REPO_ROOT / wf).read_text(encoding="utf-8"))
            self.assertIsInstance(parsed, dict)
            self.assertIn("jobs", parsed)


if __name__ == "__main__":
    unittest.main()
