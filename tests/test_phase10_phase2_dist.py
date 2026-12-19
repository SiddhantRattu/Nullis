"""Phase 2 (v0.2.6) tests: MSIX/WinGet packaging, CiteFix verifier & 4-pillar public benchmarks."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.citefix import verify_citations  # noqa: E402
from rag_agent.config import RagConfig, default_data_root, is_packaged_windows_app  # noqa: E402
from rag_agent.eval import classify_rag_error, list_pillar_benchmarks  # noqa: E402
from rag_agent.providers.base import ChatResponse  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from test_phase9 import FakeEmbedder, FakeProvider, FakeReranker  # noqa: E402


class Phase10DistributionCiteFixAndBenchmarksTests(unittest.TestCase):
    def test_msix_packaged_paths_manifest_assets_winget_and_release_ci(self) -> None:
        with patch.dict(os.environ, {"NULLIS_PACKAGED": "1"}, clear=False):
            self.assertTrue(is_packaged_windows_app())
            root_path = default_data_root()
            self.assertEqual(root_path.name.lower(), "nullis")
            with tempfile.TemporaryDirectory() as tmp:
                local_dir = Path(tmp) / "LocalApp"
                expected_root = (local_dir / "Nullis") if os.name == "nt" else (local_dir / "nullis")
                with patch.dict(
                    os.environ,
                    {
                        "LOCALAPPDATA": str(local_dir),
                        "XDG_DATA_HOME": str(local_dir),
                        "RAG_INDEX_DIR": "",
                        "RAG_LOGS_DIR": "",
                    },
                    clear=False,
                ):
                    os.environ.pop("RAG_INDEX_DIR", None)
                    os.environ.pop("RAG_LOGS_DIR", None)
                    cfg = RagConfig(config_file=Path(tmp) / "cfg.json")
                    self.assertEqual(cfg.index_dir, expected_root / "index")
                    self.assertEqual(cfg.logs_dir, expected_root / "logs")

        manifest_path = ROOT / "packaging" / "msix" / "AppxManifest.xml"
        self.assertTrue(manifest_path.exists())
        tree = ET.parse(manifest_path)
        xml_txt = ET.tostring(tree.getroot(), encoding="unicode")
        self.assertIn("FileTypeAssociation", xml_txt)
        self.assertIn("appExecutionAlias", xml_txt)
        self.assertIn("nullis.exe", xml_txt)

        expected_sizes = {
            "StoreLogo.png": (50, 50),
            "Square44x44Logo.png": (44, 44),
            "Square150x150Logo.png": (150, 150),
            "Wide310x150Logo.png": (310, 150),
        }
        assets_dir = ROOT / "packaging" / "msix" / "Assets"
        for fname, exp_size in expected_sizes.items():
            img_path = assets_dir / fname
            self.assertTrue(img_path.exists(), f"Missing MSIX asset {fname}")
            with Image.open(img_path) as im:
                self.assertEqual(im.size, exp_size)

        winget_dir = ROOT / "packaging" / "winget"
        self.assertTrue((winget_dir / "SiddhantRattu.Nullis.yaml").exists())
        self.assertTrue((winget_dir / "SiddhantRattu.Nullis.installer.yaml").exists())
        self.assertTrue((winget_dir / "SiddhantRattu.Nullis.locale.en-US.yaml").exists())
        self.assertTrue((ROOT / "scripts" / "build_msix.ps1").exists())
        self.assertTrue((ROOT / "docs" / "SIGNING_AND_RELEASE.md").exists())

        release_yml = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        self.assertIn("dotnet-version: \"8.0.x\"", release_yml)
        self.assertIn("build_msix.ps1", release_yml)

    def test_citefix_citation_verification_and_chat_endpoint(self) -> None:
        sources = [
            {
                "filename": "spec.md",
                "page": 1,
                "text": "Maximum gateway payload is 128 MB and error ERR-ING-429 triggers exponential backoff.",
            }
        ]
        good = verify_citations(
            "The limit is 128 MB with code ERR-ING-429 [spec.md, p.1].",
            sources,
        )
        self.assertEqual(good["total_citations"], 1)
        self.assertEqual(good["supported_count"], 1)
        self.assertEqual(good["support_rate"], 1.0)

        bad_num = verify_citations(
            "The limit is 256 MB [spec.md, p.1].",
            sources,
        )
        self.assertEqual(bad_num["unsupported_count"], 1)
        self.assertEqual(bad_num["claims"][0]["status"], "weak")

        missing_pg = verify_citations(
            "Rate limit is 128 MB [spec.md, p.9].",
            sources,
        )
        self.assertEqual(missing_pg["claims"][0]["status"], "missing_source")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(
                os.environ,
                {
                    "RAG_INDEX_DIR": str(root / "index"),
                    "RAG_LOGS_DIR": str(root / "logs"),
                    "RAG_CONFIG_FILE": str(root / "config.json"),
                    "RAG_PROVIDER": "ollama",
                    "RAG_LLM_MODEL": "fake:4b",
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
                    ep = client.post(
                        "/api/citations/verify",
                        json={
                            "answer": "Payload is 128 MB [spec.md, p.1].",
                            "sources": sources,
                        },
                    )
                    self.assertEqual(ep.status_code, 200)
                    self.assertEqual(ep.json()["supported_count"], 1)

                    up = client.post(
                        "/api/workspaces/default/upload",
                        files={"files": ("spec.md", b"# Spec\nMax payload is 128 MB.\n", "text/markdown")},
                    )
                    self.assertEqual(up.status_code, 200)
                    chat = client.post("/api/chat", json={"question": "What is max payload?"})
                    self.assertEqual(chat.status_code, 200)
                    cv = chat.json().get("citation_verification")
                    self.assertIsNotNone(cv)
                    self.assertEqual(cv["supported_count"], 1)

    def test_four_pillar_benchmarks_and_three_tier_error_attribution(self) -> None:
        self.assertEqual(classify_rag_error(False, 0.0, False, False), "retrieval_error")
        self.assertEqual(
            classify_rag_error(True, 1.0, False, False, {"unsupported_count": 1}),
            "hallucination",
        )
        self.assertEqual(classify_rag_error(True, 1.0, False, False, {"unsupported_count": 0}), "reasoning_error")
        self.assertEqual(classify_rag_error(True, 0.0, False, True), "hallucination")
        self.assertEqual(classify_rag_error(True, 1.0, True, False), "pass")

        pillars = list_pillar_benchmarks()
        self.assertEqual(
            [p["pillar"] for p in pillars],
            ["financebench", "frames", "kramabench", "legal_rag_bench"],
        )

        class _PillarFakeProvider(FakeProvider):
            def chat(self, model, messages, *, tools=None, temperature=0.1, num_ctx=8192, think=True):
                prompt = str(messages[-1].get("content") or "")
                low = prompt.rsplit("Question:", 1)[-1].lower()
                if "combined storage capacity" in low:
                    ans = "600 MWh combined storage with 94.5% dispatch efficiency [frames_substation_spec.md, p.1]."
                elif "emergency failover transfer" in low:
                    ans = "Firmware v4.2 handles 18 milliseconds failover [frames_substation_spec.md, p.1]."
                elif "liability cap" in low:
                    ans = "Aggregate cap is $250,000 or 12 months fees [legal_msa_master.md, p.1]."
                elif "personal data breach" in low:
                    ans = "Notification within 48 hours [legal_dpa_addendum.md, p.1]."
                elif "total net revenue" in low:
                    ans = "FY2025 total net revenue was $4,820 million with 62.4% GAAP gross margin [fy2025_10k_excerpt.md, p.1]."
                elif "long-term debt" in low:
                    ans = "Long-term debt was $1,150 million [fy2025_10k_excerpt.md, p.1]."
                elif "protocol code" in low:
                    ans = "PROT-KL-904 sets a 92.0% threshold [krama_protocol.md, p.1]."
                elif "site-us1" in low:
                    ans = "SITE-US1 enrolled 210 patients with 94.8 retention [krama_trials.csv, p.1]."
                else:
                    ans = "This information is not found in the indexed documents."
                return ChatResponse(content=ans, thinking="")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(
                os.environ,
                {
                    "RAG_INDEX_DIR": str(root / "index"),
                    "RAG_LOGS_DIR": str(root / "logs"),
                    "RAG_CONFIG_FILE": str(root / "config.json"),
                    "RAG_PROVIDER": "ollama",
                    "RAG_LLM_MODEL": "fake:4b",
                    "RAG_RAG_MODE": "direct",
                    "NULLIS_DISABLE_PRO_PLUGIN": "1",
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=root / "config.json",
                    embedder_factory=FakeEmbedder,
                    reranker_factory=FakeReranker,
                    provider_factory=_PillarFakeProvider,
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    p_list = client.get("/api/eval/pillars")
                    self.assertEqual(p_list.status_code, 200)
                    self.assertEqual(len(p_list.json()["pillars"]), 4)

                    run_resp = client.post("/api/eval/pillars/run", json={"compare_baseline": False})
                    self.assertEqual(run_resp.status_code, 200)
                    data = run_resp.json()
                    self.assertEqual(data["overall"]["pillar_count"], 4)
                    self.assertEqual(data["overall"]["avg_pass_rate"], 1.0)
                    self.assertEqual(data["overall"]["error_breakdown"]["hallucination"], 0)
                    self.assertIn("Harvard FRAMES", data["markdown_table"])

    def test_frozen_entrypoint_eval_dir_and_spec_collect_all(self) -> None:
        from rag_agent import __main__ as entry_mod
        from rag_agent.config import resolve_bundled_eval_dir

        with (
            patch.object(entry_mod, "ensure_windowless_stdio"),
            patch.object(entry_mod, "is_packaged_windows_app", return_value=True),
            patch.object(entry_mod, "run_desktop_app") as mock_desktop,
            patch("rag_agent.cli.app") as mock_cli,
            patch.object(sys, "argv", ["Nullis.exe"]),
        ):
            entry_mod.main()
            mock_desktop.assert_called_once()
            mock_cli.assert_not_called()

        with (
            patch.object(entry_mod, "ensure_windowless_stdio"),
            patch.object(entry_mod, "is_packaged_windows_app", return_value=True),
            patch.object(entry_mod, "run_desktop_app") as mock_desktop,
            patch("rag_agent.cli.app") as mock_cli,
            patch.object(sys, "argv", ["Nullis.exe", "status"]),
        ):
            entry_mod.main()
            mock_desktop.assert_not_called()
            mock_cli.assert_called_once()

        with tempfile.TemporaryDirectory() as tmp:
            fake_meipass = Path(tmp)
            (fake_meipass / "eval" / "pillars").mkdir(parents=True)
            with patch.object(sys, "_MEIPASS", str(fake_meipass), create=True):
                self.assertEqual(resolve_bundled_eval_dir(), fake_meipass / "eval")

        spec_src = (ROOT / "packaging" / "windows" / "nullis.spec").read_text(encoding="utf-8")
        self.assertIn("collect_all", spec_src)
        self.assertIn('"sqlite_vec"', spec_src)
        self.assertIn('"rapidocr_onnxruntime"', spec_src)


if __name__ == "__main__":
    unittest.main()
