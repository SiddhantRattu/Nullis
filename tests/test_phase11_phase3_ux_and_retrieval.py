"""Phase 3 tests: CREATE_NO_WINDOW fix, Visual PDF Inspector, Late Chunking & Temporal Superseding."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pymupdf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.embeddings import OnnxEmbedder  # noqa: E402
from rag_agent.ingestion import sync_paths  # noqa: E402
from rag_agent.pdf_inspector import render_pdf_page_with_highlights  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.server.hardware import _query_nvidia_gpus  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from rag_agent.tools_extra import run_sandboxed_python  # noqa: E402
from test_phase9 import FakeEmbedder, FakeProvider, FakeReranker  # noqa: E402


class Phase11Phase3Tests(unittest.TestCase):
    def test_create_no_window_prevents_console_flash(self) -> None:
        create_no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        seen_calls: list[dict[str, object]] = []

        def _fake_run(*args, **kwargs):
            del args
            seen_calls.append(
                {
                    "creationflags": int(kwargs.get("creationflags", 0)),
                    "startupinfo": kwargs.get("startupinfo"),
                }
            )
            return MagicMock(returncode=0, stdout="", stderr="")

        fake_gpu = [
            {
                "name": "Test GPU",
                "vram_total_gb": 8.0,
                "vram_used_gb": 0.5,
                "vram_free_gb": 7.5,
            }
        ]
        with (
            patch("rag_agent.server.hardware._query_nvidia_gpus_nvml", return_value=fake_gpu),
            patch("rag_agent.server.hardware.subprocess.run", side_effect=_fake_run),
        ):
            res = _query_nvidia_gpus()
        self.assertEqual(res, fake_gpu)
        self.assertEqual(len(seen_calls), 0)

        with (
            patch("rag_agent.server.hardware._query_nvidia_gpus_nvml", return_value=None),
            patch("rag_agent.server.hardware.subprocess.run", side_effect=_fake_run),
        ):
            _query_nvidia_gpus()

        with patch("rag_agent.tools_extra.subprocess.run", side_effect=_fake_run):
            run_sandboxed_python("import numpy as np\nprint(np.mean([2, 4]))")

        self.assertEqual(len(seen_calls), 2)
        for call_info in seen_calls:
            if os.name == "nt":
                self.assertEqual(call_info["creationflags"], create_no_win)
                si = call_info["startupinfo"]
                self.assertIsNotNone(si)
                self.assertTrue(bool(si.dwFlags & subprocess.STARTF_USESHOWWINDOW))
                self.assertEqual(si.wShowWindow, subprocess.SW_HIDE)
            else:
                self.assertEqual(call_info["creationflags"], 0)
                self.assertIsNone(call_info["startupinfo"])

    def test_visual_pdf_bounding_box_source_inspector(self) -> None:
        chat_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "chat.js").read_text(
            encoding="utf-8"
        )
        self.assertIn("Inspect PDF Page", chat_js)
        self.assertIn("page-preview", chat_js)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "spec_bbox.pdf"
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text(
                (72, 96),
                "Gateway payload limit is 128 MB and code ERR-ING-429 triggers backoff.",
                fontsize=12,
            )
            doc.save(str(pdf_path))
            doc.close()

            png_bytes, boxes = render_pdf_page_with_highlights(
                pdf_path,
                1,
                "Gateway payload limit is 128 MB and code ERR-ING-429",
            )
            self.assertTrue(png_bytes.startswith(b"\x89PNG"))
            self.assertGreaterEqual(len(boxes), 1)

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
                cfg = rt.load_config()
                store = rt.open_store(cfg, "default")
                try:
                    sync_paths([pdf_path], store, FakeEmbedder(), cfg)
                    doc_id = store.list_documents()[0]["doc_id"]
                finally:
                    store.close()

                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    prev = client.get(
                        f"/api/workspaces/default/documents/{doc_id}/page-preview",
                        params={"page": 1, "q": "128 MB ERR-ING-429"},
                    )
                    self.assertEqual(prev.status_code, 200)
                    self.assertEqual(prev.headers["content-type"], "image/png")
                    self.assertTrue(prev.content.startswith(b"\x89PNG"))
                    self.assertGreaterEqual(int(prev.headers["x-highlight-count"]), 1)

    def test_late_chunking_onnx_span_pooling_and_ingestion(self) -> None:
        cfg = RagConfig(
            embed_provider="onnx",
            embed_model="nomic-ai/nomic-embed-text-v1.5",
            enable_late_chunking=True,
        )
        embedder = OnnxEmbedder(cfg)
        # Mock _build_feeds_and_run to return distinct token hidden states across two spans
        prefix_len = len(str(embedder.spec.get("doc_prefix") or ""))
        fake_hidden = np.array(
            [
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                ]
            ],
            dtype=np.float32,
        )
        fake_attn = np.array([[1, 1, 1, 1]], dtype=np.int64)
        fake_enc = MagicMock(
            offsets=[
                (prefix_len + 0, prefix_len + 5),
                (prefix_len + 6, prefix_len + 12),
                (prefix_len + 14, prefix_len + 20),
                (prefix_len + 21, prefix_len + 28),
            ]
        )
        with patch.object(
            embedder,
            "_build_feeds_and_run",
            return_value=({"last_hidden_state": fake_hidden}, fake_attn, [fake_enc]),
        ):
            vecs = embedder.embed_document_late_chunking(
                "First chunk! Second chunk!",
                [(0, 12), (14, 28)],
            )
        self.assertEqual(vecs.shape, (2, 4))
        self.assertGreater(vecs[0, 0], 0.9)
        self.assertGreater(vecs[1, 1], 0.9)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc_path = root / "late.md"
            doc_path.write_text("# Section 1\nAlpha facts.\n\n# Section 2\nBeta facts.\n", encoding="utf-8")
            late_cfg = RagConfig(
                index_dir=root / "idx",
                logs_dir=root / "logs",
                embed_provider="onnx",
                embed_model="nomic-ai/nomic-embed-text-v1.5",
                enable_late_chunking=True,
                chunk_size_chars=30,
                chunk_overlap_chars=0,
            )
            store = HybridStore(late_cfg.index_dir / "workspaces" / "default" / "store.db")
            try:
                fake_emb = MagicMock()
                fake_emb.embed_document_late_chunking.side_effect = (
                    lambda full_text, spans: np.tile(
                        np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(spans), 1)
                    )
                )
                res = sync_paths([doc_path], store, fake_emb, late_cfg)
                self.assertEqual(res.indexed, 1)
                self.assertTrue(fake_emb.embed_document_late_chunking.called)
                self.assertFalse(fake_emb.embed_documents.called)
            finally:
                store.close()

    def test_temporal_superseding_archives_old_versions_and_exposes_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc_path = root / "policy.md"
            doc_path.write_text("# Retention Policy\nArchived payload limit is 100 MB.\n", encoding="utf-8")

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
                cfg = rt.load_config()
                store = rt.open_store(cfg, "default")
                try:
                    sync_paths([doc_path], store, FakeEmbedder(), cfg)
                    doc_id = store.list_documents()[0]["doc_id"]
                    self.assertEqual(store.list_documents()[0]["version"], 1)

                    # Update file -> v1 archived, v2 active
                    doc_path.write_text(
                        "# Retention Policy\nCurrent payload limit is 250 MB.\n",
                        encoding="utf-8",
                    )
                    sync_paths([doc_path], store, FakeEmbedder(), cfg)

                    docs_after = store.list_documents()
                    self.assertEqual(docs_after[0]["version"], 2)
                    self.assertEqual(store.total_chunks(include_archived=False), 1)
                    self.assertEqual(store.total_chunks(include_archived=True), 2)

                    # Superseded v1 facts must not appear in search, while v2 appears
                    self.assertEqual(store.bm25_search("100 MB", top_k=5), [])
                    hits_v2 = store.bm25_search("250 MB", top_k=5)
                    self.assertEqual(len(hits_v2), 1)
                    self.assertEqual(hits_v2[0]["version"], 2)
                finally:
                    store.close()

                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    hist = client.get(f"/api/workspaces/default/documents/{doc_id}/history")
                    self.assertEqual(hist.status_code, 200)
                    payload = hist.json()
                    self.assertEqual(payload["current_version"], 2)
                    self.assertEqual(len(payload["archived_chunks"]), 1)
                    self.assertIn("100 MB", payload["archived_chunks"][0]["text"])
                    self.assertTrue(payload["archived_chunks"][0]["superseded_at"])

    def test_ui_mode_general_default_and_developer_toggle(self) -> None:
        ui_root = ROOT / "src" / "rag_agent" / "ui"
        self.assertIn("devOnly: true", (ui_root / "views" / "finetune.js").read_text(encoding="utf-8"))
        self.assertIn("devOnly: true", (ui_root / "views" / "benchmarks.js").read_text(encoding="utf-8"))
        self.assertIn("devOnly: true", (ui_root / "views" / "enterprise.js").read_text(encoding="utf-8"))
        self.assertIn("isViewVisible", (ui_root / "core" / "registry.js").read_text(encoding="utf-8"))
        self.assertIn("isViewVisible", (ui_root / "main.js").read_text(encoding="utf-8"))
        settings_js = (ui_root / "views" / "settings.js").read_text(encoding="utf-8")
        self.assertIn("general-only", settings_js)
        self.assertIn("dev-only", settings_js)
        self.assertIn("buildGeneralPresets", settings_js)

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
                os.environ.pop("RAG_UI_MODE", None)
                rt = ServerRuntime(
                    config_path=root / "config.json",
                    embedder_factory=FakeEmbedder,
                    reranker_factory=FakeReranker,
                    provider_factory=FakeProvider,
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    h = client.get("/api/health")
                    self.assertEqual(h.status_code, 200)
                    self.assertEqual(h.json()["ui_mode"], "general")

                    p = client.get("/api/plugins")
                    self.assertEqual(p.status_code, 200)
                    self.assertEqual(p.json()["ui_mode"], "general")
                    self.assertIn("pro_active", p.json())
                    self.assertFalse(p.json()["pro_active"])

                    sw_dev = client.patch("/api/settings", json={"ui_mode": "developer"})
                    self.assertEqual(sw_dev.status_code, 200)
                    self.assertEqual(client.get("/api/health").json()["ui_mode"], "developer")

                    sw_gen = client.patch("/api/settings", json={"ui_mode": "general"})
                    self.assertEqual(sw_gen.status_code, 200)
                    self.assertEqual(client.get("/api/health").json()["ui_mode"], "general")

                    bad = client.patch("/api/settings", json={"ui_mode": "hacker_mode"})
                    self.assertEqual(bad.status_code, 400)

    def test_provider_reconnect_endpoint_and_ui_controls(self) -> None:
        ui_root = ROOT / "src" / "rag_agent" / "ui"
        self.assertIn("btn-sidebar-reconnect", (ui_root / "index.html").read_text(encoding="utf-8"))
        main_js = (ui_root / "main.js").read_text(encoding="utf-8")
        self.assertIn("provider-offline-banner", main_js)
        self.assertIn("/api/providers/reconnect", main_js)
        self.assertIn("btn-gen-reconnect", (ui_root / "views" / "settings.js").read_text(encoding="utf-8"))

        class _FlakyProvider(FakeProvider):
            attempts = 0

            def list_models(self, include_capabilities: bool = False):
                _FlakyProvider.attempts += 1
                if _FlakyProvider.attempts == 1:
                    raise ConnectionError("Connection refused: Ollama not running")
                return super().list_models(include_capabilities=include_capabilities)

        class _AlwaysOfflineProvider(FakeProvider):
            def list_models(self, include_capabilities: bool = False):
                raise ConnectionError("Still offline")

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
                # 1. Reachable provider reconnects immediately without launching Ollama
                rt_ok = ServerRuntime(
                    config_path=root / "cfg_ok.json",
                    embedder_factory=FakeEmbedder,
                    reranker_factory=FakeReranker,
                    provider_factory=FakeProvider,
                )
                with TestClient(create_app(runtime=rt_ok, enable_watcher=False)) as client:
                    with patch("rag_agent.server.app.launch_ollama_background") as mock_launch:
                        res = client.post("/api/providers/reconnect", json={"auto_start": True})
                        self.assertEqual(res.status_code, 200)
                        body = res.json()
                        self.assertTrue(body["ok"])
                        self.assertFalse(body["started_ollama"])
                        mock_launch.assert_not_called()

                # 2. Offline Ollama -> launches background Ollama -> poll succeeds
                _FlakyProvider.attempts = 0
                rt_flaky = ServerRuntime(
                    config_path=root / "cfg_flaky.json",
                    embedder_factory=FakeEmbedder,
                    reranker_factory=FakeReranker,
                    provider_factory=_FlakyProvider,
                )
                with TestClient(create_app(runtime=rt_flaky, enable_watcher=False)) as client:
                    with (
                        patch("rag_agent.server.app.launch_ollama_background", return_value=True) as mock_launch,
                        patch("rag_agent.server.app.time.sleep", return_value=None),
                    ):
                        res = client.post("/api/providers/reconnect", json={"auto_start": True, "wait_seconds": 1.0})
                        self.assertEqual(res.status_code, 200)
                        body = res.json()
                        self.assertTrue(body["ok"])
                        self.assertTrue(body["started_ollama"])
                        mock_launch.assert_called_once()

                # 3. Unreachable even when launcher unavailable -> clean ok=False error payload
                rt_off = ServerRuntime(
                    config_path=root / "cfg_off.json",
                    embedder_factory=FakeEmbedder,
                    reranker_factory=FakeReranker,
                    provider_factory=_AlwaysOfflineProvider,
                )
                with TestClient(create_app(runtime=rt_off, enable_watcher=False)) as client:
                    with patch("rag_agent.server.app.launch_ollama_background", return_value=False):
                        res = client.post("/api/providers/reconnect", json={"auto_start": True})
                        self.assertEqual(res.status_code, 200)
                        body = res.json()
                        self.assertFalse(body["ok"])
                        self.assertFalse(body["started_ollama"])
                        self.assertIn("Still offline", body["error"])

    def test_security_hardening_host_csrf_upload_delete_sandbox_duckdb_csv_updater(self) -> None:
        from rag_agent.duckdb_tool import validate_readonly_sql
        from rag_agent.extractor import _neutralize_csv_cell
        from rag_agent.updater import check_for_updates

        with self.assertRaises(ValueError):
            validate_readonly_sql("SELECT getenv('SECRET')")
        with self.assertRaises(ValueError):
            validate_readonly_sql("SELECT current_setting('threads')")

        self.assertEqual(_neutralize_csv_cell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0")
        self.assertEqual(_neutralize_csv_cell("+1-415-555-0199"), "'+1-415-555-0199")
        self.assertEqual(_neutralize_csv_cell("-42.5%"), "-42.5%")

        upd = check_for_updates("0.2.5", "owner/repo/../../evil")
        self.assertFalse(upd["configured"])

        fmt_blocked = run_sandboxed_python("print('{0}'.format(1))")
        self.assertFalse(fmt_blocked["ok"])

        seen_envs: list[dict[str, str]] = []

        def _fake_sub(*args, **kwargs):
            del args
            seen_envs.append(dict(kwargs.get("env") or {}))
            return MagicMock(returncode=0, stdout="3.0\n", stderr="")

        with (
            patch.dict(
                os.environ,
                {
                    "RAG_OPENAI_API_KEY": "sk-secret-value",
                    "NULLIS_LICENSE_PRIVATE_KEY": "priv-secret-value",
                },
                clear=False,
            ),
            patch("rag_agent.tools_extra.subprocess.run", side_effect=_fake_sub),
        ):
            res = run_sandboxed_python("import numpy as np\nprint(np.mean([2, 4]))")
            self.assertTrue(res["ok"])
        self.assertEqual(len(seen_envs), 1)
        self.assertNotIn("RAG_OPENAI_API_KEY", seen_envs[0])
        self.assertNotIn("NULLIS_LICENSE_PRIVATE_KEY", seen_envs[0])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            watched_doc = root / "watched_secret.md"
            watched_doc.write_text("# Private\nDo not unlink me via API.\n", encoding="utf-8")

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
                with TestClient(create_app(runtime=rt, enable_watcher=False)) as client:
                    # Host & CSRF guards
                    self.assertEqual(
                        client.get("/api/health", headers={"Host": "evil.example:8420"}).status_code,
                        403,
                    )
                    self.assertEqual(
                        client.post(
                            "/api/workspaces",
                            json={"name": "csrf_ws"},
                            headers={"Origin": "https://evil.example"},
                        ).status_code,
                        403,
                    )
                    self.assertEqual(
                        client.post(
                            "/api/workspaces",
                            json={"name": "csrf_ws"},
                            headers={"Sec-Fetch-Site": "cross-site"},
                        ).status_code,
                        403,
                    )
                    self.assertEqual(
                        client.post(
                            "/api/workspaces",
                            json={"name": "trusted_ws"},
                            headers={"Origin": "http://127.0.0.1:8420", "Sec-Fetch-Site": "same-origin"},
                        ).status_code,
                        200,
                    )

                    # Windows reserved filename rejected
                    bad_up = client.post(
                        "/api/workspaces/default/upload",
                        files={"files": ("CON.txt", b"hello", "text/plain")},
                    )
                    self.assertEqual(bad_up.status_code, 400)

                    # Sync external file -> ?delete_file=true must NOT unlink file outside data/uploads/
                    sync_r = client.post(
                        "/api/workspaces/default/sync",
                        json={"paths": [str(watched_doc)], "force": True, "prune": False},
                    )
                    self.assertEqual(sync_r.status_code, 200)
                    docs = client.get("/api/workspaces/default/documents").json()["documents"]
                    ext_doc_id = next(d["doc_id"] for d in docs if d["filename"] == "watched_secret.md")
                    del_ext = client.delete(
                        f"/api/workspaces/default/documents/{ext_doc_id}?delete_file=true"
                    )
                    self.assertEqual(del_ext.status_code, 200)
                    self.assertTrue(watched_doc.exists())

                    # Uploaded file inside data/uploads/ CAN still be deleted when delete_file=true
                    up_ok = client.post(
                        "/api/workspaces/default/upload",
                        files={"files": ("uploaded_copy.md", b"hello", "text/markdown")},
                    )
                    self.assertEqual(up_ok.status_code, 200)
                    docs2 = client.get("/api/workspaces/default/documents").json()["documents"]
                    up_doc = next(d for d in docs2 if d["filename"] == "uploaded_copy.md")
                    self.assertTrue(Path(up_doc["path"]).exists())
                    del_up = client.delete(
                        f"/api/workspaces/default/documents/{up_doc['doc_id']}?delete_file=true"
                    )
                    self.assertEqual(del_up.status_code, 200)
                    self.assertFalse(Path(up_doc["path"]).exists())

    def test_desktop_log_path_and_ui_bugfix_regressions(self) -> None:
        desktop_src = (ROOT / "src" / "rag_agent" / "desktop.py").read_text(encoding="utf-8")
        self.assertIn("default_data_root() / \"logs\"", desktop_src)

        ui_root = ROOT / "src" / "rag_agent" / "ui" / "views"
        kb_js = (ui_root / "knowledge.js").read_text(encoding="utf-8")
        self.assertIn('e.target.value = ""', kb_js)
        self.assertIn('showToast(err.message, "err")', kb_js)

        chat_js = (ui_root / "chat.js").read_text(encoding="utf-8")
        self.assertIn('imgEl?.addEventListener("error"', chat_js)
        self.assertIn('/api/workspaces/${encodeURIComponent(next)}/activate', chat_js)
        self.assertIn('appState.activeModel && !hasActiveInList', chat_js)

        settings_js = (ui_root / "settings.js").read_text(encoding="utf-8")
        self.assertIn("async function refreshPluginSettingsSlot()", settings_js)
        self.assertGreaterEqual(settings_js.count("refreshPluginSettingsSlot()"), 3)

    def test_provider_status_reconnect_and_windows_launch(self) -> None:
        from rag_agent.server import hardware as hw_mod

        class _FlakyProvider(FakeProvider):
            online = True

            def list_models(self, include_capabilities: bool = False):
                if not self.online:
                    raise ConnectionError("Ollama daemon stopped")
                return super().list_models(include_capabilities=include_capabilities)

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
                    provider_factory=_FlakyProvider,
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    st_ok = client.get("/api/providers/status")
                    self.assertEqual(st_ok.status_code, 200)
                    self.assertTrue(st_ok.json()["ok"])
                    self.assertGreaterEqual(st_ok.json()["model_count"], 1)

                    _FlakyProvider.online = False
                    st_down = client.get("/api/providers/status")
                    self.assertEqual(st_down.status_code, 200)
                    self.assertFalse(st_down.json()["ok"])
                    self.assertIn("stopped", st_down.json()["error"])

                    def _fake_launch(*, prefer_gui: bool = False) -> bool:
                        _FlakyProvider.online = True
                        return True

                    with patch("rag_agent.server.app.launch_ollama_background", side_effect=_fake_launch):
                        rec = client.post(
                            "/api/providers/reconnect",
                            json={"auto_start": True, "wait_seconds": 2.0},
                        )
                    self.assertEqual(rec.status_code, 200)
                    self.assertTrue(rec.json()["ok"])
                    self.assertTrue(rec.json()["started_ollama"])

        # Verify launch_ollama_background avoids DETACHED_PROCESS + CREATE_NO_WINDOW conflict
        with tempfile.TemporaryDirectory() as tmp_bin:
            ollama_dir = Path(tmp_bin) / "Programs" / "Ollama"
            ollama_dir.mkdir(parents=True, exist_ok=True)
            cli_exe = ollama_dir / "ollama.exe"
            gui_exe = ollama_dir / "ollama app.exe"
            cli_exe.write_bytes(b"")
            gui_exe.write_bytes(b"")
            calls: list[tuple[list[str], dict[str, Any]]] = []

            def _fake_popen(cmd, **kwargs):
                calls.append((list(cmd), dict(kwargs)))
                return MagicMock()

            with (
                patch.object(hw_mod.os, "name", "nt"),
                patch.dict(os.environ, {"LOCALAPPDATA": tmp_bin}, clear=False),
                patch.object(hw_mod.shutil, "which", return_value=str(cli_exe)),
                patch.object(hw_mod.subprocess, "Popen", side_effect=_fake_popen),
            ):
                self.assertTrue(hw_mod.launch_ollama_background())
                self.assertTrue(hw_mod.launch_ollama_background(prefer_gui=True))

            self.assertEqual(len(calls), 2)
            cli_cmd, cli_kw = calls[0]
            gui_cmd, gui_kw = calls[1]
            self.assertEqual(cli_cmd[1:], ["serve"])
            detached_flag = getattr(hw_mod.subprocess, "DETACHED_PROCESS", 0x00000008)
            create_no_win = getattr(hw_mod.subprocess, "CREATE_NO_WINDOW", 0x08000000)
            self.assertEqual(cli_kw["creationflags"] & detached_flag, 0)
            self.assertNotEqual(cli_kw["creationflags"] & create_no_win, 0)
            self.assertEqual(Path(gui_cmd[0]).name, "ollama app.exe")
            self.assertEqual(gui_kw["creationflags"] & create_no_win, 0)
            self.assertNotIn("startupinfo", gui_kw)

        ui_dir = ROOT / "src" / "rag_agent" / "ui"
        main_js = (ui_dir / "main.js").read_text(encoding="utf-8")
        self.assertIn("/api/providers/status", main_js)
        self.assertIn('window.addEventListener("focus"', main_js)
        self.assertIn('document.addEventListener("visibilitychange"', main_js)
        self.assertIn('on("provider:reconnect"', main_js)
        self.assertIn('on("provider:check"', main_js)

        chat_js = (ui_dir / "views" / "chat.js").read_text(encoding="utf-8")
        self.assertIn('emit("provider:check")', chat_js)
        self.assertIn("btn-inline-reconnect", chat_js)

        settings_js = (ui_dir / "views" / "settings.js").read_text(encoding="utf-8")
        self.assertIn('emit(res.ok ? "app:refresh" : "provider:check")', settings_js)

    def test_batch_a_audit_settings_atomicity_and_input_guards(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from rag_agent.enterprise import AuditLog

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Concurrent AuditLog writes must preserve hash-chain validity
            audit = AuditLog(root / "audit.db")
            try:
                def _write_evt(idx: int) -> None:
                    audit.record("concurrent_evt", workspace="default", details={"i": idx})

                with ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(_write_evt, range(40)))
                ver = audit.verify_chain()
                self.assertTrue(ver["valid"], f"Corrupted audit chain: {ver}")
                self.assertEqual(ver["total_events"], 40)
            finally:
                audit.close()

            # 2. Settings secret sentinel protection, atomic patch, workspace 400s, eval_file restriction, init-samples gate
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
                    # Masked sentinel "***set***" must NOT overwrite saved secret
                    self.assertEqual(
                        client.patch(
                            "/api/settings",
                            json={"openai_api_key": "sk-real-secret", "hf_token": "hf_real_secret"},
                        ).status_code,
                        200,
                    )
                    self.assertEqual(
                        client.patch(
                            "/api/settings",
                            json={"openai_api_key": "***set***", "hf_token": "***set***", "temperature": 0.3},
                        ).status_code,
                        200,
                    )
                    self.assertEqual(rt.load_config().openai_api_key, "sk-real-secret")
                    self.assertEqual(rt.load_config().hf_token, "hf_real_secret")

                    # Atomic PATCH: bad second key must NOT persist valid first key
                    bad_patch = client.patch(
                        "/api/settings",
                        json={"temperature": 0.99, "unknown_bad_key": 123},
                    )
                    self.assertEqual(bad_patch.status_code, 400)
                    self.assertAlmostEqual(rt.load_config().temperature, 0.3, places=2)

                    # Invalid workspace names return 400 (never 500)
                    for ep, body in (
                        ("/api/search", {"query": "hi", "workspace": "!!!"}),
                        ("/api/chat", {"question": "hi", "workspace": "!!!"}),
                        ("/api/threads", {"title": "t", "workspace": "!!!"}),
                        ("/api/extract", {"fields": ["a"], "workspace": "!!!"}),
                        ("/api/eval/run", {"workspace": "!!!", "questions": [{"q": "x"}]}),
                    ):
                        r = client.post(ep, json=body)
                        self.assertEqual(r.status_code, 400, f"Expected 400 on {ep}, got {r.status_code}")

                    # /api/eval/run rejects arbitrary eval_file outside eval/
                    bad_eval = client.post(
                        "/api/eval/run",
                        json={"eval_file": str(root / "config.json")},
                    )
                    self.assertEqual(bad_eval.status_code, 400)

                    # /api/onboarding/init-samples respects vault lock (423)
                    with patch("rag_agent.server.app._is_vault_locked", return_value=True):
                        locked_init = client.post("/api/onboarding/init-samples")
                        self.assertEqual(locked_init.status_code, 423)

        kb_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "knowledge.js").read_text(encoding="utf-8")
        self.assertIn("opt.remove()", kb_js)
        self.assertIn("appState.workspaces.includes(prev)", kb_js)


if __name__ == "__main__":
    unittest.main()


class BatchBRetrievalAndSystemFixesTests(unittest.TestCase):
    def test_citefix_checks_secondary_chunk_on_same_page(self) -> None:
        from rag_agent.citefix import verify_citations

        class _SelectiveReranker:
            def score_pairs(self, pairs):
                scores = []
                for _q, doc_text in pairs:
                    scores.append(0.92 if "42 million" in doc_text else 0.05)
                return scores

        sources = [
            {"filename": "report.pdf", "page": 3, "text": "Unrelated table of contents entry."},
            {"filename": "report.pdf", "page": 3, "text": "Revenue grew to $42 million in Q4 2025."},
        ]
        res = verify_citations(
            "Revenue grew to $42 million in Q4 2025 [report.pdf, p.3].",
            sources,
            reranker=_SelectiveReranker(),
            min_score=0.2,
        )
        self.assertEqual(res["total_citations"], 1)
        self.assertEqual(res["supported_count"], 1)
        self.assertEqual(res["unsupported_count"], 0)

    def test_archived_chunks_excluded_from_dense_search_and_extractor(self) -> None:
        from rag_agent.config import RagConfig
        from rag_agent.extractor import _get_doc_chunks
        from rag_agent.ingestion import sync_paths
        from rag_agent.store import HybridStore
        from test_phase9 import FakeEmbedder, FakeReranker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc_active = root / "active.txt"
            doc_arch = root / "archived.txt"
            doc_active.write_text("Active contract clause about uptime 99.9 percent.", encoding="utf-8")
            doc_arch.write_text("Archived old contract clause about uptime 95 percent.", encoding="utf-8")

            cfg = RagConfig(
                index_dir=root / "idx",
                logs_dir=root / "logs",
                config_file=root / "cfg.json",
            )
            cfg.ensure_dirs()
            store = HybridStore(cfg.index_dir / "workspaces" / "default")
            try:
                embedder = FakeEmbedder()
                sync_paths([doc_active, doc_arch], store, embedder, cfg)
                docs = {d["filename"]: d["doc_id"] for d in store.list_documents()}
                arch_doc_id = docs["archived.txt"]
                store.conn.execute("UPDATE chunks SET archived = 1 WHERE doc_id = ?", (arch_doc_id,))
                store.conn.commit()

                hits = store.dense_search(embedder.embed_query("contract uptime"), top_k=10)
                self.assertTrue(all(h["doc_id"] != arch_doc_id for h in hits))

                ext_chunks = _get_doc_chunks(
                    store,
                    embedder,
                    FakeReranker(),
                    arch_doc_id,
                    "contract uptime",
                    top_k=5,
                )
                self.assertEqual(ext_chunks, [])
            finally:
                store.close()

    def test_agent_execute_tool_handles_none_and_non_dict_args(self) -> None:
        from rag_agent.agent import RagAgent
        from rag_agent.config import RagConfig
        from rag_agent.store import HybridStore
        from test_phase9 import FakeEmbedder, FakeProvider, FakeReranker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = RagConfig(
                index_dir=root / "idx",
                logs_dir=root / "logs",
                config_file=root / "cfg.json",
            )
            cfg.ensure_dirs()
            store = HybridStore(cfg.index_dir / "workspaces" / "default")
            try:
                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), FakeProvider())
                res_none = agent._execute_tool(
                    "search_documents",
                    {"query": "hello", "top_k": None},
                    [],
                    set(),
                )
                self.assertIsInstance(res_none, tuple)
                self.assertIsInstance(res_none[0], str)

                res_bad = agent._execute_tool("search_documents", "not-a-dict", [], set())  # type: ignore[arg-type]
                self.assertIsInstance(res_bad, tuple)
                self.assertIn("query must be non-empty", res_bad[0].lower())
            finally:
                store.close()

    def test_query_nvidia_gpus_handles_timeout(self) -> None:
        import subprocess
        from rag_agent.server import hardware

        with (
            patch.object(hardware, "_query_nvidia_gpus_nvml", return_value=None),
            patch("rag_agent.server.hardware.subprocess.run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 3)),
        ):
            self.assertEqual(hardware._query_nvidia_gpus(), [])

    def test_quick_add_path_does_not_fallback_on_http_423(self) -> None:
        import io
        import urllib.error
        from rag_agent.win_integration import quick_add_path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "doc.txt"
            f.write_text("hello", encoding="utf-8")

            class _OkHealth:
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            calls = {"n": 0}

            def _fake_urlopen(req, timeout=0):
                calls["n"] += 1
                if calls["n"] == 1:
                    return _OkHealth()
                raise urllib.error.HTTPError(
                    req.full_url,
                    423,
                    "Vault Locked",
                    {},
                    io.BytesIO(b'{"detail":"Vault is locked"}'),
                )

            with (
                patch("rag_agent.win_integration.urllib.request.urlopen", side_effect=_fake_urlopen),
                patch("rag_agent.win_integration.sync_paths") as mock_direct_sync,
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    quick_add_path(f, config_path=root / "cfg.json", project_root=root)
                self.assertIn("423", str(ctx.exception))
                mock_direct_sync.assert_not_called()

    def test_watcher_retains_dirty_hash_when_vault_locked(self) -> None:
        import time as _time
        from rag_agent.server.watcher import FolderWatcherManager

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "watched"
            folder.mkdir()
            note = folder / "note.txt"
            note.write_text("version 1", encoding="utf-8")

            outcomes = iter([{"vault_locked": True, "indexed": 0}, {"vault_locked": False, "indexed": 1}])
            seen_calls: list[int] = []

            def _sync_cb(ws, folders):
                seen_calls.append(len(seen_calls) + 1)
                return next(outcomes)

            mgr = FolderWatcherManager(sync_callback=_sync_cb, debounce_seconds=0.04)
            mgr.start({"default": [str(folder)]})
            try:
                note.write_text("version 2", encoding="utf-8")
                mgr._schedule_sync("default", "modified", str(note))

                deadline = _time.monotonic() + 2.0
                while len(seen_calls) < 1 and _time.monotonic() < deadline:
                    _time.sleep(0.02)
                self.assertEqual(len(seen_calls), 1)
                _time.sleep(0.05)

                # Vault was locked on attempt 1, so re-scheduling same content B must NOT be skipped
                mgr._schedule_sync("default", "modified", str(note))
                deadline = _time.monotonic() + 2.0
                while len(seen_calls) < 2 and _time.monotonic() < deadline:
                    _time.sleep(0.02)
                self.assertEqual(len(seen_calls), 2)
            finally:
                mgr.stop()


class BatchCFrontendUiAndCssFixesTests(unittest.TestCase):
    def test_api_charts_and_css_fixes(self) -> None:
        ui_dir = Path(__file__).resolve().parent.parent / "src" / "rag_agent" / "ui"
        api_js = (ui_dir / "core" / "api.js").read_text(encoding="utf-8")
        self.assertIn("export function extractErrorDetail(", api_js)
        self.assertIn("export async function copyText(", api_js)
        self.assertIn('data-file="${fname}" data-page="${page}"', api_js)
        self.assertNotIn('data-file="${esc(fname)}"', api_js)
        self.assertIn("const blk = codeBlocks[Number(codeMatch[1])];", api_js)
        self.assertIn("if (blk) {", api_js)

        charts_js = (ui_dir / "core" / "charts.js").read_text(encoding="utf-8")
        self.assertIn("angle >= Math.PI * 2 - 1e-4", charts_js)
        self.assertIn('fill-rule="evenodd"', charts_js)
        self.assertIn("<circle ", charts_js)

        app_css = (ui_dir / "app.css").read_text(encoding="utf-8")
        self.assertIn(".app-shell.sidebar-collapsed #btn-sidebar-reconnect", app_css)
        self.assertIn("min-height: 0;", app_css)
        self.assertIn(".badge-warn {", app_css)
        self.assertIn(".table-wrap {", app_css)
        self.assertIn(".mt-md {", app_css)

    def test_views_and_main_js_hardening(self) -> None:
        ui_dir = Path(__file__).resolve().parent.parent / "src" / "rag_agent" / "ui"

        main_js = (ui_dir / "main.js").read_text(encoding="utf-8")
        self.assertIn('apiJson("/api/workspaces").catch(', main_js)
        self.assertIn("const runCommand = (cmd) =>", main_js)

        chat_js = (ui_dir / "views" / "chat.js").read_text(encoding="utf-8")
        self.assertIn("extractErrorDetail", chat_js)
        self.assertIn("copyText", chat_js)
        self.assertIn("let _activeStreamController = null;", chat_js)
        self.assertIn("let _onboardingDismissed = false;", chat_js)
        self.assertIn("if (ob.vault_locked)", chat_js)
        self.assertIn("Stream ended unexpectedly before completion.", chat_js)
        self.assertIn("if (appState.streaming) return;", chat_js)
        self.assertIn("_lastSyncedProvider", chat_js)
        self.assertNotIn("if (!msgId) return;\n  actions.classList.remove(\"hidden\");", chat_js)

        models_js = (ui_dir / "views" / "models.js").read_text(encoding="utf-8")
        self.assertIn("let _hfPollInFlight = false;", models_js)
        self.assertIn('appState.activeView !== "models"', models_js)
        self.assertIn("_hfVisibilityBound", models_js)
        self.assertIn("installedSet.has(f.filename)", models_js)
        self.assertIn("triggerBtn.disabled = true;", models_js)
        self.assertIn("/api/models?provider=ollama&include_capabilities=false", models_js)

        settings_js = (ui_dir / "views" / "settings.js").read_text(encoding="utf-8")
        self.assertIn("let _settingsFormDirty = false;", settings_js)
        self.assertIn("let _activeLlmModel = \"\";", settings_js)
        self.assertIn("const setPresetField =", settings_js)
        self.assertIn("body.openai_api_key = apiKeyVal;", settings_js)

        enterprise_js = (ui_dir / "views" / "enterprise.js").read_text(encoding="utf-8")
        self.assertIn("Promise.allSettled([", enterprise_js)
        self.assertIn('emit("app:refresh");', enterprise_js)
        self.assertNotIn('on("view:changed"', enterprise_js)

        finetune_js = (ui_dir / "views" / "finetune.js").read_text(encoding="utf-8")
        self.assertIn("extractErrorDetail(", finetune_js)

        benchmarks_js = (ui_dir / "views" / "benchmarks.js").read_text(encoding="utf-8")
        self.assertIn('const compareBaseline = $("eval-baseline-check").checked;', benchmarks_js)
        self.assertIn('$("btn-run-pillars").disabled = true;', benchmarks_js)
