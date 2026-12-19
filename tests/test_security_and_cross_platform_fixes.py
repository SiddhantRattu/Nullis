"""Regression tests for Security, Backend (Windows & Linux), General Mode, and UI fixes."""

from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
from fastapi.testclient import TestClient

from rag_agent.config import GENERAL_MODE_DEFAULTS, build_general_mode_defaults, is_packaged_app
from rag_agent.duckdb_tool import _apply_duckdb_pre_load_limits, execute_table_query
from rag_agent.ingestion import ChunkRecord, DocumentMeta, discover_files
from rag_agent.mcp_server import LocalMCPServer
from rag_agent.model_hub import (
    _is_trusted_runtime_download_url,
    _safe_extract_runtime_archive,
    _select_llama_release_assets,
    _validate_archive_flat_name,
)
from rag_agent.server.app import ServerRuntime, _is_trusted_origin, create_app
from rag_agent.server.watcher import FolderWatcherManager
from rag_agent.settings import _validate_service_url
from rag_agent.store import HybridStore
from rag_agent.tools_extra import run_sandboxed_python


class SecurityAndCrossPlatformRegressionTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Python Sandbox Security Hardening
    # ------------------------------------------------------------------
    def test_python_sandbox_blocks_stdlib_module_reexport_escapes(self) -> None:
        payloads = [
            "import statistics\nprint(statistics.sys.modules['os'])",
            "from fractions import sys\nprint(sys.version)",
            "import fractions\nprint(fractions.operator)",
            "import json\nprint(json.codecs)",
            "import math\ngetattr(math, '__spec__')",
        ]
        for code in payloads:
            res = run_sandboxed_python(code, timeout_s=5.0)
            self.assertFalse(res["ok"], f"Sandbox escape payload unexpectedly succeeded: {code!r} -> {res}")

    def test_python_sandbox_allows_legitimate_math_and_statistics(self) -> None:
        code = (
            "import math, statistics, json\n"
            "vals = [10, 20, 30, 40]\n"
            "print(json.dumps({'mean': statistics.mean(vals), 'sqrt': round(math.sqrt(16), 2)}))\n"
        )
        res = run_sandboxed_python(code, timeout_s=5.0)
        self.assertTrue(res["ok"], f"Legitimate math/statistics failed: {res.get('stderr')}")
        parsed = json.loads(res["stdout"].strip())
        self.assertEqual(parsed["mean"], 25)
        self.assertEqual(parsed["sqrt"], 4.0)

    # ------------------------------------------------------------------
    # 2. DuckDB Pre-Load Security Limits
    # ------------------------------------------------------------------
    def test_duckdb_pre_load_limits_applied_before_registration(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            csv_path = root / "sample.csv"
            csv_path.write_text("name,val\nalpha,10\nbeta,20\n", encoding="utf-8")
            store = HybridStore(root / "idx")
            try:
                meta = DocumentMeta(
                    doc_id="csv1",
                    filename="sample.csv",
                    path=str(csv_path),
                    sha256="hcsv1",
                    page_count=1,
                    chunk_count=1,
                    indexed_at="2026-01-01T00:00:00+00:00",
                )
                chunk = ChunkRecord(
                    doc_id="csv1",
                    filename="sample.csv",
                    page=1,
                    section="Sheet1",
                    chunk_index=0,
                    text="name,val alpha 10 beta 20",
                    contextual_text="name,val alpha 10 beta 20",
                )
                store.upsert_document(meta, [chunk], np.ones((1, 4), dtype=np.float32))
                store.set_meta("embed_model", "test-embed")
                store.set_meta("embed_dim", "4")
                order: list[str] = []

                from rag_agent import duckdb_tool as dt

                orig_pre = dt._apply_duckdb_pre_load_limits
                orig_reg = dt._register_tables

                def _tracked_pre(conn):
                    order.append("pre_load_limits")
                    return orig_pre(conn)

                def _tracked_reg(conn, tables):
                    order.append("register_tables")
                    return orig_reg(conn, tables)

                with patch.object(dt, "_apply_duckdb_pre_load_limits", side_effect=_tracked_pre), patch.object(
                    dt, "_register_tables", side_effect=_tracked_reg
                ):
                    raw = execute_table_query(store, "SELECT SUM(val) AS total FROM sample")
                parsed = json.loads(raw)
                self.assertNotIn("error", parsed, raw)
                self.assertEqual(order[:2], ["pre_load_limits", "register_tables"])
                self.assertEqual(parsed["rows"][0]["total"], 30)
            finally:
                store.close()

    # ------------------------------------------------------------------
    # 3. SSRF / Metadata URL Validation & Credential Clearing on Base URL Change
    # ------------------------------------------------------------------
    def test_service_url_validation_blocks_metadata_and_embedded_creds(self) -> None:
        # Allowed local / normal endpoints
        self.assertEqual(_validate_service_url("http://127.0.0.1:11434", field_name="ollama_host"), "http://127.0.0.1:11434")
        self.assertEqual(_validate_service_url("https://api.openai.com/v1", field_name="openai_base_url"), "https://api.openai.com/v1")

        # Blocked cloud metadata & embedded credentials
        for bad_url in (
            "http://169.254.169.254/latest/meta-data/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://user:pass@127.0.0.1:11434",
            "http://0.0.0.0:11434",
            "file:///etc/passwd",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad_url}"):
                _validate_service_url(bad_url, field_name="openai_base_url")

    def test_patch_settings_clears_api_key_when_base_url_changes(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "openai_base_url": "https://api.openai.com/v1",
                        "openai_api_key": "sk-secret-openai-key",
                        "magnitude_base_url": "http://127.0.0.1:10100/inference/v1",
                        "magnitude_api_key": "mag-secret-key",
                    }
                ),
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
                    # Changing openai_base_url without providing openai_api_key clears the old secret
                    r1 = client.patch(
                        "/api/settings",
                        json={"openai_base_url": "https://attacker.example.com/v1"},
                    )
                    self.assertEqual(r1.status_code, 200, r1.text)
                    self.assertEqual(rt.load_config().openai_api_key, "")

                    # Changing magnitude_base_url without providing magnitude_api_key clears it
                    r2 = client.patch(
                        "/api/settings",
                        json={"magnitude_base_url": "http://127.0.0.1:10200/inference/v1"},
                    )
                    self.assertEqual(r2.status_code, 200, r2.text)
                    self.assertEqual(rt.load_config().magnitude_api_key, "")

    # ------------------------------------------------------------------
    # 4. Origin / Port Enforcement & Optional API Token Auth
    # ------------------------------------------------------------------
    def test_origin_check_rejects_cross_port_localhost_and_token_auth_works(self) -> None:
        self.assertTrue(_is_trusted_origin("http://127.0.0.1:8420", request_host="127.0.0.1:8420"))
        self.assertTrue(_is_trusted_origin("http://localhost:8420", request_host="127.0.0.1:8420"))
        self.assertFalse(_is_trusted_origin("http://localhost:9999", request_host="127.0.0.1:8420"))
        self.assertFalse(_is_trusted_origin("https://evil.example.com", request_host="127.0.0.1:8420"))
        self.assertTrue(_is_trusted_origin("https://tauri.localhost", request_host="127.0.0.1:8420"))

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
                    "RAG_API_TOKEN": "super-secret-token-123",
                },
                clear=False,
            ):
                rt = ServerRuntime(config_path=cfg_file)
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    # /api/health stays reachable for local health probes; other /api/* require token
                    self.assertEqual(client.get("/api/health").status_code, 200)
                    unauth = client.get("/api/settings")
                    self.assertEqual(unauth.status_code, 401)
                    wrong = client.get("/api/settings", headers={"Authorization": "Bearer wrong"})
                    self.assertEqual(wrong.status_code, 401)
                    authed = client.get("/api/settings", headers={"Authorization": "Bearer super-secret-token-123"})
                    self.assertEqual(authed.status_code, 200)

    # ------------------------------------------------------------------
    # 5. General Mode Safe Overlap & Preserving Existing Indexed Embedder
    # ------------------------------------------------------------------
    def test_general_mode_defaults_safe_overlap_and_preserves_existing_embedder(self) -> None:
        defaults = build_general_mode_defaults(recommended_num_ctx=8192)
        self.assertEqual(defaults["chunk_overlap_chars"], 200)
        self.assertEqual(defaults["temperature"], 0.15)
        self.assertIn("chunk_overlap_chars", GENERAL_MODE_DEFAULTS)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            # Developer previously set chunk_size=2400, chunk_overlap=1400, and custom ollama embedder
            cfg_file.write_text(
                json.dumps(
                    {
                        "ui_mode": "developer",
                        "chunk_size_chars": 2400,
                        "chunk_overlap_chars": 1400,
                        "embed_provider": "ollama",
                        "embed_model": "nomic-embed-text:latest",
                    }
                ),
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
                # Seed an indexed chunk in default workspace under nomic-embed-text:latest
                store = rt.open_store(rt.load_config(), "default")
                try:
                    meta = DocumentMeta(
                        doc_id="doc1",
                        filename="guide.txt",
                        path=str(root / "guide.txt"),
                        sha256="abc123",
                        page_count=1,
                        chunk_count=1,
                        indexed_at="2026-01-01T00:00:00+00:00",
                    )
                    chunk = ChunkRecord(
                        doc_id="doc1",
                        filename="guide.txt",
                        page=1,
                        section="Intro",
                        chunk_index=0,
                        text="Sample indexed chunk text.",
                        contextual_text="Sample indexed chunk text.",
                    )
                    store.upsert_document(meta, [chunk], np.ones((1, 4), dtype=np.float32))
                    store.set_meta("embed_model", "nomic-embed-text:latest")
                    store.set_meta("embed_dim", "4")
                finally:
                    store.close()

                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    # Must NOT HTTP 500 when chunk_overlap_chars was 1400, and must preserve existing embedder
                    r = client.patch(
                        "/api/settings",
                        json={"ui_mode": "general", "apply_general_defaults": True},
                    )
                    self.assertEqual(r.status_code, 200, r.text)
                    eff = r.json()["effective"]
                    self.assertEqual(eff["ui_mode"], "general")
                    self.assertEqual(eff["chunk_size_chars"], 1200)
                    self.assertEqual(eff["chunk_overlap_chars"], 200)
                    self.assertEqual(eff["embed_provider"], "ollama")
                    self.assertEqual(eff["embed_model"], "nomic-embed-text:latest")

    # ------------------------------------------------------------------
    # 6. Model Hub Archive Safety, Symlink Handling & Linux Asset Selection
    # ------------------------------------------------------------------
    def test_model_hub_archive_safety_and_tar_so_symlinks(self) -> None:
        self.assertTrue(_is_trusted_runtime_download_url("https://github.com/ggml-org/llama.cpp/releases/download/b1/a.zip"))
        self.assertTrue(_is_trusted_runtime_download_url("https://objects.githubusercontent.com/some/file.tar.gz"))
        self.assertFalse(_is_trusted_runtime_download_url("http://127.0.0.1:8080/llama.zip"))
        self.assertFalse(_is_trusted_runtime_download_url("https://evil.example.com/llama.zip"))

        with self.assertRaises(ValueError):
            _validate_archive_flat_name("CON.dll")
        with self.assertRaises(ValueError):
            _validate_archive_flat_name("../escape.so")

        # Verify tar.gz preserves/materializes .so version symlinks
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            tar_path = root / "llama-linux.tar.gz"
            exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
            with tarfile.open(tar_path, "w:gz") as tf:
                bin_bytes = b"#!/bin/sh\necho ok\n"
                ti_bin = tarfile.TarInfo(f"build/bin/{exe_name}")
                ti_bin.size = len(bin_bytes)
                tf.addfile(ti_bin, io.BytesIO(bin_bytes))

                so_bytes = b"ELF-LIB-DATA"
                ti_so = tarfile.TarInfo("build/bin/libllama.so.0.0.1")
                ti_so.size = len(so_bytes)
                tf.addfile(ti_so, io.BytesIO(so_bytes))

                ti_link = tarfile.TarInfo("build/bin/libllama.so.0")
                ti_link.type = tarfile.SYMTYPE
                ti_link.linkname = "libllama.so.0.0.1"
                tf.addfile(ti_link)

            out_dir = root / "runtime"
            bin_path = _safe_extract_runtime_archive(tar_path, out_dir, require_binary=True)
            self.assertIsNotNone(bin_path)
            self.assertTrue((out_dir / "libllama.so.0.0.1").is_file())
            self.assertTrue((out_dir / "libllama.so.0").exists())

            # Zip with too many files rejected
            bomb_zip = root / "too_many.zip"
            with zipfile.ZipFile(bomb_zip, "w") as zf:
                for i in range(255):
                    zf.writestr(f"f{i}.txt", "x")
            with self.assertRaises(ValueError):
                _safe_extract_runtime_archive(bomb_zip, root / "out_bomb", require_binary=False)

    def test_linux_auto_backend_prefers_vulkan_when_gpu_present(self) -> None:
        assets = [
            {"name": "llama-b9999-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://github.com/a/cpu.tar.gz"},
            {"name": "llama-b9999-bin-ubuntu-vulkan-x64.tar.gz", "browser_download_url": "https://github.com/a/vk.tar.gz"},
        ]
        with patch("rag_agent.model_hub.os.name", "posix"), patch("rag_agent.model_hub.sys.platform", "linux"), patch(
            "platform.machine", return_value="x86_64"
        ):
            backend, picked = _select_llama_release_assets(assets, backend="auto", has_nvidia_gpu=True)
            self.assertEqual(backend, "vulkan")
            self.assertIn("vulkan", picked[0]["name"])

    # ------------------------------------------------------------------
    # 7. MCP JSON-RPC Notifications, Store ReDoS/FTS5, Ingestion Symlinks, Watcher ENOSPC
    # ------------------------------------------------------------------
    def test_mcp_notifications_return_none(self) -> None:
        srv = LocalMCPServer(store=MagicMock())
        self.assertIsNone(srv.handle_rpc({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertIsNone(srv.handle_rpc({"jsonrpc": "2.0", "method": "initialized"}))
        resp = srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "ping"})
        self.assertIsNotNone(resp)
        self.assertEqual(resp["id"], 1)

    def test_store_redos_guard_and_long_fts5_query(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store = HybridStore(Path(tmp) / "idx")
            try:
                meta = DocumentMeta(
                    doc_id="d1",
                    filename="notes.txt",
                    path=str(Path(tmp) / "notes.txt"),
                    sha256="h1",
                    page_count=1,
                    chunk_count=1,
                    indexed_at="2026-01-01T00:00:00+00:00",
                )
                chunk = ChunkRecord(
                    doc_id="d1",
                    filename="notes.txt",
                    page=1,
                    section="S1",
                    chunk_index=0,
                    text="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!",
                    contextual_text="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!",
                )
                store.upsert_document(meta, [chunk], np.ones((1, 4), dtype=np.float32))
                store.set_meta("embed_model", "test-embed")
                store.set_meta("embed_dim", "4")
                # Catastrophic backtracking pattern must fall back safely without hanging
                hits = store.exact_text_search("(a+)+b", max_results=5)
                self.assertEqual(hits, [])

                # 100-token FTS5 query must not raise OperationalError
                long_q = " ".join(f"word{i}" for i in range(100))
                fts_hits = store.bm25_search(long_q, top_k=5)
                self.assertIsInstance(fts_hits, list)
            finally:
                store.close()

    def test_ingestion_discover_files_skips_symlinks(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            real_dir = root / "docs"
            real_dir.mkdir()
            (real_dir / "keep.txt").write_text("ok", encoding="utf-8")
            secret = root / "outside.txt"
            secret.write_text("secret", encoding="utf-8")
            link_path = real_dir / "leak.txt"
            try:
                os.symlink(secret, link_path)
            except (OSError, NotImplementedError):
                self.skipTest("Symlink creation requires elevated privileges on this Windows host")
            found = discover_files(real_dir)
            names = [p.name for p in found]
            self.assertIn("keep.txt", names)
            self.assertNotIn("leak.txt", names)

    def test_watcher_handles_enospc_gracefully(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            watch_dir = Path(tmp) / "watched"
            watch_dir.mkdir()
            watcher = FolderWatcherManager(sync_callback=lambda ws, paths: {"indexed": 0})
            fake_observer = MagicMock()
            fake_observer.schedule.side_effect = OSError(28, "inotify watch limit reached")
            with patch("rag_agent.server.watcher.Observer", return_value=fake_observer):
                watcher.start({"default": [str(watch_dir)]})
            st = watcher.status()
            self.assertFalse(st["active"])
            self.assertTrue(st["watch_errors"])

    # ------------------------------------------------------------------
    # 8. Desktop Linux Import Guard, CLI MCP Fix & Frontend Security/UX Invariants
    # ------------------------------------------------------------------
    def test_cross_platform_guards_and_frontend_invariants(self) -> None:
        self.assertIsInstance(is_packaged_app(), bool)

        desktop_src = (SRC / "rag_agent" / "desktop.py").read_text(encoding="utf-8")
        self.assertIn('if sys.platform == "win32":', desktop_src)
        self.assertIn('"SIGTERM"', desktop_src)

        cli_src = (SRC / "rag_agent" / "cli.py").read_text(encoding="utf-8")
        self.assertIn("import os", cli_src)
        self.assertIn("ws_mgr.open_store(cfg.active_workspace)", cli_src)
        self.assertNotIn("ws_mgr.workspace_dir(", cli_src)

        ui_dir = SRC / "rag_agent" / "ui"
        api_js = (ui_dir / "core" / "api.js").read_text(encoding="utf-8")
        charts_js = (ui_dir / "core" / "charts.js").read_text(encoding="utf-8")
        registry_js = (ui_dir / "core" / "registry.js").read_text(encoding="utf-8")
        main_js = (ui_dir / "main.js").read_text(encoding="utf-8")
        models_js = (ui_dir / "views" / "models.js").read_text(encoding="utf-8")
        kb_js = (ui_dir / "views" / "knowledge.js").read_text(encoding="utf-8")
        chat_js = (ui_dir / "views" / "chat.js").read_text(encoding="utf-8")
        extract_js = (ui_dir / "views" / "extract.js").read_text(encoding="utf-8")
        app_css = (ui_dir / "app.css").read_text(encoding="utf-8")

        self.assertIn("export function isSafePluginModuleUrl", api_js)
        self.assertIn("export function downloadBlob", api_js)
        self.assertIn("&#39;", charts_js)
        self.assertIn("prevView.onDeactivate", registry_js)
        self.assertIn("!e.altKey", main_js)
        self.assertIn("isSafePluginModuleUrl", main_js)
        self.assertIn('id="btn-hf-use-ollama"', models_js)
        self.assertNotIn('class="btn btn-ghost btn-sm hidden dev-only" id="btn-hf-use-ollama"', models_js)
        self.assertIn('class="row-between mt-sm general-only"', models_js)
        self.assertIn("activeKbWorkspace()", kb_js)
        self.assertIn("btn-upload-reindex-retry", kb_js)
        self.assertIn("e.isComposing", chat_js)
        self.assertIn('src="${esc(previewUrl)}"', chat_js)
        self.assertIn("hideInGeneralSidebar: true", extract_js)
        self.assertIn(".mt-xs { margin-top: 6px; }", app_css)
        self.assertIn(".composer-btn-stop", app_css)
        self.assertIn("flex: 1;\n  min-height: 0;", app_css)


if __name__ == "__main__":
    unittest.main()
