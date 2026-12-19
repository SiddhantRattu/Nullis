"""Wave 1 Phase 3 tests: 8 GB -> 1,000 GB hardware profiles, Brain Picker, --mmproj, Proof Tour & Air-Gap Shield."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.model_hub import (  # noqa: E402
    build_catalog,
    compute_hardware_fit,
    list_installed_models,
    load_models_catalog_payload,
    select_brain_picks,
)
from rag_agent.providers.hf_local import LlamaServerManager, resolve_mmproj_path  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.server.hardware import compute_hardware_profile, inspect_hardware  # noqa: E402
from test_phase1 import FakeReranker  # noqa: E402
from test_phase9 import FakeEmbedder  # noqa: E402


class _FakeProvider:
    name = "fake"

    def list_models(self, include_capabilities: bool = False):
        return []

    def close(self) -> None:
        return None


class Wave1Phase3Tests(unittest.TestCase):
    def test_hardware_profiles_8gb_to_1000gb_and_brain_picks(self) -> None:
        cases = [
            (8.0, [], "tier_8gb_cpu", "qwen2.5-3b"),
            (16.0, [], "tier_16gb_ram_or_6gb_gpu", "qwen3-4b"),
            (16.0, [{"name": "RTX 4060", "vram_total_gb": 8.0}], "tier_8gb_gpu", "qwen3-4b"),
            (32.0, [{"name": "RX 7800 XT", "vram_total_gb": 16.0}], "tier_12_16gb_gpu", "qwen3-8b"),
            (64.0, [{"name": "RTX 4090", "vram_total_gb": 24.0}], "tier_24gb_gpu", "qwen3-30b-a3b"),
            (
                64.0,
                [{"name": "RTX 3090", "vram_total_gb": 24.0}, {"name": "RTX 3090", "vram_total_gb": 24.0}],
                "tier_32_48gb_gpu",
                "qwen3-32b",
            ),
            (128.0, [{"name": "RTX 6000 Ada", "vram_total_gb": 48.0}], "tier_64_128gb_workstation", "llama-3.3-70b"),
            (
                1024.0,
                [{"name": "B200", "vram_total_gb": 192.0}, {"name": "B200", "vram_total_gb": 192.0}, {"name": "B200", "vram_total_gb": 192.0}],
                "tier_160_1000gb_cluster",
                "qwen3-235b-a22b",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            payload = load_models_catalog_payload(models_dir)
            self.assertGreaterEqual(len(payload["models"]), 12)

            for ram_gb, gpus, expected_tier, expected_balanced_id in cases:
                prof = compute_hardware_profile(ram_gb, gpus)
                self.assertEqual(prof["tier_id"], expected_tier)
                hw = {"ram": {"total_gb": ram_gb}, "gpus": gpus}
                cat = build_catalog(models_dir, hw)
                picks = select_brain_picks(cat, hw)
                self.assertEqual(picks["tier_id"], expected_tier)
                self.assertIsNotNone(picks["fast"])
                self.assertEqual(picks["balanced"]["id"], expected_balanced_id)
                self.assertIsNotNone(picks["deep"])

            # MoE full-VRAM fit on 24 GB GPU + hybrid offload fit on 16 GB GPU + 32 GB RAM
            moe_entry = next(m for m in payload["models"] if m["id"] == "qwen3-30b-a3b")
            fit_vram, _ = compute_hardware_fit(
                moe_entry,
                {"ram": {"total_gb": 64.0}, "gpus": [{"name": "RTX 4090", "vram_total_gb": 24.0}]},
            )
            self.assertEqual(fit_vram, "recommended")
            fit, label = compute_hardware_fit(
                moe_entry,
                {"ram": {"total_gb": 32.0}, "gpus": [{"name": "RTX 4060 Ti", "vram_total_gb": 16.0}]},
            )
            self.assertEqual(fit, "fits")
            self.assertIn("MoE", label)

            fake_amd = [
                {
                    "name": "AMD Radeon RX 7900 XT",
                    "vendor": "amd",
                    "vram_total_gb": 20.0,
                    "vram_used_gb": 0.0,
                    "vram_free_gb": 20.0,
                    "is_discrete": True,
                }
            ]
            with (
                patch("rag_agent.server.hardware._query_nvidia_gpus", return_value=[]),
                patch("rag_agent.server.hardware._query_non_nvidia_gpus_windows", return_value=fake_amd),
                patch("rag_agent.server.hardware._query_non_nvidia_gpus_linux", return_value=fake_amd),
            ):
                hw_amd = inspect_hardware(env={})
                self.assertEqual(hw_amd["guidance"]["hardware_profile"]["tier_id"], "tier_24gb_gpu")

    def test_mmproj_resolution_and_llama_server_cli_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            rt_dir = root / "rt"
            models_dir.mkdir()
            rt_dir.mkdir()
            exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
            (rt_dir / exe_name).write_bytes(b"MZ")

            model_file = models_dir / "gemma-3-4b-it-Q4_K_M.gguf"
            mmproj_file = models_dir / "mmproj-model-f16.gguf"
            model_file.write_bytes(b"GGUF-MAIN")
            mmproj_file.write_bytes(b"GGUF-MMPROJ")

            # mmproj side files are hidden from selectable LLM list
            installed = list_installed_models(models_dir)
            self.assertEqual([m["filename"] for m in installed], ["gemma-3-4b-it-Q4_K_M.gguf"])

            resolved = resolve_mmproj_path(model_file)
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.resolve(), mmproj_file.resolve())

            seen_cmds: list[list[str]] = []

            class _Proc:
                def poll(self):
                    return None

                def terminate(self):
                    return None

                def wait(self, timeout=None):
                    return 0

            def _fake_popen(cmd, **kwargs):
                seen_cmds.append(list(cmd))
                return _Proc()

            fake_resp = MagicMock()
            fake_resp.status_code = 200
            fake_client = MagicMock()
            fake_client.get.return_value = fake_resp
            fake_client.__enter__.return_value = fake_client
            fake_client.__exit__.return_value = False

            mgr = LlamaServerManager()
            try:
                with patch("rag_agent.providers.hf_local.subprocess.Popen", side_effect=_fake_popen):
                    with patch("rag_agent.providers.hf_local.httpx.Client", return_value=fake_client):
                        mgr.ensure_running(model_file, runtime_dir=rt_dir, check_vram=False)
                self.assertEqual(len(seen_cmds), 1)
                self.assertIn("--mmproj", seen_cmds[0])
                idx = seen_cmds[0].index("--mmproj")
                self.assertEqual(Path(seen_cmds[0][idx + 1]).resolve(), mmproj_file.resolve())
                self.assertTrue(mgr.status(rt_dir)["mmproj_loaded"])
            finally:
                mgr.stop()

    def test_proof_tour_catalog_api_and_ui_markers(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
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
                    provider_factory=lambda _c: _FakeProvider(),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    r_cat = client.get("/api/hf/catalog")
                    self.assertEqual(r_cat.status_code, 200)
                    cat_data = r_cat.json()
                    self.assertIn("brain_picks", cat_data)
                    self.assertIn("balanced", cat_data["brain_picks"])
                    self.assertIn("hardware_profile", cat_data)
                    self.assertIn("catalog_meta", cat_data)

                    r_ref = client.post("/api/hf/catalog/refresh", json={})
                    self.assertEqual(r_ref.status_code, 200)
                    self.assertTrue(r_ref.json()["ok"])
                    self.assertFalse(r_ref.json()["refreshed"])

                    r_tour = client.post("/api/onboarding/proof-tour")
                    self.assertEqual(r_tour.status_code, 200, r_tour.text)
                    tour = r_tour.json()
                    self.assertTrue(tour["ok"])
                    names = [Path(f).name for f in tour["files"]]
                    self.assertIn("sample_apartment_lease.pdf", names)
                    self.assertIn("sample_household_budget.csv", names)
                    self.assertGreaterEqual(tour["sync"]["indexed"], 2)

                    r_idx = client.get("/")
                    self.assertEqual(r_idx.status_code, 200)
                    self.assertIn("btn-airgap-shield", r_idx.text)
                    self.assertIn("privacy-passport-dialog", r_idx.text)

                    r_models = client.get("/static/views/models.js")
                    self.assertEqual(r_models.status_code, 200)
                    self.assertIn("Best Pick for Your PC", r_models.text)
                    self.assertIn("btn-hf-check-catalog", r_models.text)
                    self.assertNotIn("#3b82f6", r_models.text.lower())

                    r_chat = client.get("/static/views/chat.js")
                    self.assertEqual(r_chat.status_code, 200)
                    self.assertIn("btn-start-proof-tour", r_chat.text)
                    self.assertIn("btn-inline-reindex", r_chat.text)

                    r_kb = client.get("/static/views/knowledge.js")
                    self.assertEqual(r_kb.status_code, 200)
                    self.assertIn("btn-kb-reindex", r_kb.text)

    def test_workspace_reindex_recovers_from_embedding_mismatch(self) -> None:
        import numpy as np

        class _AltEmbedder:
            def embed_documents(self, texts):
                return np.ones((len(texts), 24), dtype=np.float32)

            def embed_query(self, text):
                return np.ones(24, dtype=np.float32)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            active_emb = {"fn": FakeEmbedder()}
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
                    embedder_factory=lambda _c: active_emb["fn"],
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: _FakeProvider(),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    r_tour = client.post("/api/onboarding/proof-tour")
                    self.assertEqual(r_tour.status_code, 200, r_tour.text)

                    # Simulate switching embedder to ONNX 24-dim model
                    active_emb["fn"] = _AltEmbedder()
                    client.patch(
                        "/api/settings",
                        json={"embed_provider": "onnx", "embed_model": "nomic-ai/nomic-embed-text-v1.5"},
                    )

                    # Search now fails with 409 EmbeddingMismatchError
                    r_bad = client.post("/api/search", json={"query": "rent", "workspace": "default"})
                    self.assertEqual(r_bad.status_code, 409, r_bad.text)

                    # 1-click Reindex resolves mismatch cleanly in-place
                    r_re = client.post("/api/workspaces/default/reindex")
                    self.assertEqual(r_re.status_code, 200, r_re.text)
                    re_data = r_re.json()
                    self.assertTrue(re_data["ok"])
                    self.assertGreaterEqual(re_data["chunks"], 1)
                    self.assertEqual(re_data["embed_model"], "nomic-ai/nomic-embed-text-v1.5")
                    self.assertEqual(re_data["embed_dim"], 24)

                    # Search succeeds immediately after re-indexing
                    r_ok = client.post("/api/search", json={"query": "rent", "workspace": "default"})
                    self.assertEqual(r_ok.status_code, 200, r_ok.text)
                    self.assertGreaterEqual(len(r_ok.json().get("hybrid", [])), 1)


if __name__ == "__main__":
    unittest.main()
