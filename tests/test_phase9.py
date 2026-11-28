"""Offline tests for Phase 9 (Packaging, Windows Shell Integration, Auto-Updater & Commercial Readiness)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rag_agent import win_integration
from rag_agent.agent import RagAgent
from rag_agent.config import RagConfig
from rag_agent.enterprise import (
    AuditLog,
    generate_license_keypair,
    get_template,
    issue_license_key,
    list_templates,
    verify_license_key,
)
from rag_agent.ingestion import sync_paths
from rag_agent.providers.base import ChatResponse, ModelCapabilities, ModelInfo, StreamChunk
from rag_agent.server import ServerRuntime, create_app
from rag_agent.store import HybridStore
from rag_agent.updater import (
    check_for_updates,
    is_newer_version,
    parse_checksums_file,
    parse_semver,
    verify_sha256,
)
from rag_agent.workspaces import WorkspaceManager


class FakeRegistry:
    """In-memory HKCU registry double for cross-platform, side-effect-free testing."""

    def __init__(self) -> None:
        self.keys: dict[str, dict[str, str]] = {}

    def set_value(self, key_path: str, name: str, value: str) -> None:
        self.keys.setdefault(key_path, {})[name] = value

    def get_value(self, key_path: str, name: str) -> str | None:
        return self.keys.get(key_path, {}).get(name)

    def delete_value(self, key_path: str, name: str) -> bool:
        bucket = self.keys.get(key_path)
        if not bucket or name not in bucket:
            return False
        del bucket[name]
        return True

    def key_exists(self, key_path: str) -> bool:
        return key_path in self.keys

    def delete_tree(self, key_path: str) -> bool:
        prefix = key_path + "\\"
        targets = [k for k in self.keys if k == key_path or k.startswith(prefix)]
        if not targets:
            return False
        for k in targets:
            del self.keys[k]
        return True


class FakeEmbedder:
    DIM = 16

    def __init__(self, _config=None):
        self.model = "fake-embed"

    def _vec(self, text: str):
        import numpy as np

        vec = np.zeros(self.DIM, dtype=np.float32)
        low = text.lower()
        vec[0] = 1.0 if ("nebula" in low or "payload" in low) else 0.1
        vec[1] = 1.0 if ("rate" in low or "limit" in low) else 0.1
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed_documents(self, texts: list[str]):
        import numpy as np

        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.DIM), dtype=np.float32)

    def embed_query(self, query: str):
        return self._vec(query)


class FakeReranker:
    def __init__(self, _config=None):
        pass

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5):
        out = []
        for idx, c in enumerate(candidates[:top_k]):
            item = dict(c)
            item["rerank_score"] = round(0.9 - idx * 0.05, 4)
            out.append(item)
        return out


class FakeProvider:
    name = "fake"

    def __init__(self, _config=None):
        self.seen_system_prompts: list[str] = []

    def list_models(self, include_capabilities: bool = True):
        return [
            ModelInfo(
                name="fake:4b",
                provider="fake",
                capabilities=ModelCapabilities(tools=False, thinking=False, context_length=8192),
            )
        ]

    def get_capabilities(self, model: str):
        return ModelCapabilities(tools=False, thinking=False, context_length=8192)

    def chat(self, model, messages, *, tools=None, temperature=0.1, num_ctx=8192, think=True):
        if messages and messages[0]["role"] == "system":
            self.seen_system_prompts.append(messages[0]["content"])
        return ChatResponse(content="Max payload is 128 MB [spec.md, p.1].", thinking="")

    def stream_chat(self, model, messages, *, tools=None, temperature=0.1, num_ctx=8192, think=True):
        if messages and messages[0]["role"] == "system":
            self.seen_system_prompts.append(messages[0]["content"])
        yield StreamChunk(kind="token", text="Answer with [spec.md, p.1].")


class Phase9UpdaterTests(unittest.TestCase):
    def test_semver_checksum_and_update_checker(self):
        self.assertEqual(parse_semver("v1.2.3"), (1, 2, 3))
        self.assertEqual(parse_semver("0.2"), (0, 2, 0))
        self.assertTrue(is_newer_version("v0.2.0", "0.1.0"))
        self.assertFalse(is_newer_version("v0.1.0", "0.1.0"))

        payload = b"hello local hybrid rag"
        import hashlib

        digest = hashlib.sha256(payload).hexdigest()
        self.assertTrue(verify_sha256(payload, digest.upper()))
        self.assertFalse(verify_sha256(payload, "0" * 64))

        sums = parse_checksums_file(f"{digest}  local-hybrid-rag-v0.2.0-windows.zip\n")
        self.assertEqual(sums["local-hybrid-rag-v0.2.0-windows.zip"], digest)

        unconfigured = check_for_updates("0.1.0", "")
        self.assertFalse(unconfigured["configured"])
        self.assertFalse(unconfigured["update_available"])

        def mock_fetch(_url: str):
            return {
                "tag_name": "v0.3.0",
                "html_url": "https://github.com/acme/rag/releases/tag/v0.3.0",
                "published_at": "2026-12-01T00:00:00Z",
                "body": "Installer + Tauri shell",
                "assets": [
                    {
                        "name": "local-hybrid-rag-v0.3.0-windows.zip",
                        "browser_download_url": "https://example.com/rag.zip",
                    },
                    {
                        "name": "SHA256SUMS.txt",
                        "browser_download_url": "https://example.com/SHA256SUMS.txt",
                    },
                ],
            }

        res = check_for_updates("0.1.0", "acme/rag", fetcher=mock_fetch)
        self.assertTrue(res["configured"])
        self.assertTrue(res["update_available"])
        self.assertEqual(res["latest_version"], "0.3.0")
        self.assertEqual(res["asset_name"], "local-hybrid-rag-v0.3.0-windows.zip")
        self.assertEqual(res["sha256_url"], "https://example.com/SHA256SUMS.txt")


class Phase9EnterpriseTests(unittest.TestCase):
    def test_templates_and_agent_prompt_injection(self):
        templates = list_templates()
        ids = {t["id"] for t in templates}
        self.assertEqual(ids, {"general", "engineering", "legal", "financial", "medical"})
        legal = get_template("legal")
        self.assertIn("governing_law", legal["extract_fields"])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            doc = tmp / "spec.md"
            doc.write_text("# Limits\nMax payload is 128 MB.\n", encoding="utf-8")
            cfg = RagConfig(
                index_dir=tmp / "index",
                logs_dir=tmp / "logs",
                config_file=tmp / "config.json",
                active_template="legal",
            )
            cfg.ensure_dirs()
            store = HybridStore(cfg.index_dir / "workspaces" / "default" / "store.db")
            try:
                sync_paths([doc], store, FakeEmbedder(), cfg)
                provider = FakeProvider()
                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), provider)
                agent.ask("What is the liability limit?", log_trace=False)
                self.assertTrue(provider.seen_system_prompts)
                self.assertIn("Domain focus (Legal)", provider.seen_system_prompts[0])
            finally:
                store.close()

    def test_offline_license_issuance_and_tamper_expiry(self):
        comm = verify_license_key("")
        self.assertTrue(comm["valid"])
        self.assertEqual(comm["tier"], "community")
        self.assertEqual(comm["algorithm"], "Ed25519")

        # Must refuse issuance when no private key is supplied (no client-side shared secret!)
        with self.assertRaises(ValueError):
            issue_license_key("Acme Legal LLP", tier="pro")

        pair1 = generate_license_keypair()
        pair2 = generate_license_keypair()
        key = issue_license_key(
            "Acme Legal LLP",
            tier="pro",
            seats=5,
            expires="2027-01-15",
            private_key=pair1["private_key"],
        )
        self.assertTrue(key.startswith("NULLIS2."))

        ok = verify_license_key(key, public_key=pair1["public_key"], today=date(2026, 11, 28))
        self.assertTrue(ok["valid"])
        self.assertEqual(ok["tier"], "pro")
        self.assertEqual(ok["seats"], 5)
        self.assertEqual(ok["algorithm"], "Ed25519")
        self.assertIn("audit_compliance_export", ok["features"])

        # Reject key signed by a different private key
        wrong_pub = verify_license_key(key, public_key=pair2["public_key"], today=date(2026, 11, 28))
        self.assertFalse(wrong_pub["valid"])
        self.assertEqual(wrong_pub["tier"], "community")

        # Reject legacy symmetric keys
        legacy = verify_license_key("LRAG1.Zm9v.YmFy", public_key=pair1["public_key"])
        self.assertFalse(legacy["valid"])
        self.assertIn("symmetric", legacy["error"].lower())

        expired = verify_license_key(key, public_key=pair1["public_key"], today=date(2027, 2, 1))
        self.assertFalse(expired["valid"])
        self.assertIn("expired", expired["error"].lower())

        # Tamper 1 character inside payload / signature
        tampered = key[:-4] + ("AAAA" if not key.endswith("AAAA") else "BBBB")
        bad = verify_license_key(tampered, public_key=pair1["public_key"])
        self.assertFalse(bad["valid"])
        self.assertEqual(bad["tier"], "community")

    def test_audit_log_hash_chain_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log = AuditLog(Path(tmpdir) / "audit.db")
            try:
                e1 = log.record("upload", workspace="default", details={"files": ["a.pdf"]})
                e2 = log.record("chat", workspace="default", details={"model": "qwen3.5:4b"})
                self.assertEqual(e2["prev_hash"], e1["entry_hash"])
                check = log.verify_chain()
                self.assertTrue(check["valid"])
                self.assertEqual(check["total_events"], 2)

                csv_out = log.export_csv()
                self.assertIn("a.pdf", csv_out)
                json_out = json.loads(log.export_json())
                self.assertTrue(json_out["integrity"]["valid"])
                self.assertEqual(len(json_out["events"]), 2)

                # Simulate unauthorized DB row tampering
                log.conn.execute(
                    "UPDATE audit_events SET details_json = '{\"files\":[\"hacked.pdf\"]}' WHERE id = 1"
                )
                log.conn.commit()
                tamper_check = log.verify_chain()
                self.assertFalse(tamper_check["valid"])
                self.assertEqual(tamper_check["broken_at_id"], 1)
            finally:
                log.close()


class Phase9WindowsAndPackagingTests(unittest.TestCase):
    def test_registry_integration_and_quick_add(self):
        reg = FakeRegistry()
        st0 = win_integration.get_integration_status(registry=reg, project_root=ROOT)
        self.assertTrue(st0["supported"])
        self.assertFalse(st0["context_menu_enabled"])
        self.assertFalse(st0["autostart_enabled"])

        st1 = win_integration.set_context_menu(True, registry=reg, project_root=ROOT)
        st1 = win_integration.set_autostart(True, registry=reg, project_root=ROOT)
        self.assertTrue(st1["context_menu_enabled"])
        self.assertTrue(st1["autostart_enabled"])
        self.assertEqual(
            reg.get_value(r"Software\Classes\SystemFileAssociations\.pdf\shell\Nullis", ""),
            win_integration.MENU_LABEL,
        )

        win_integration.set_context_menu(False, registry=reg, project_root=ROOT)
        win_integration.set_autostart(False, registry=reg, project_root=ROOT)
        st2 = win_integration.get_integration_status(registry=reg, project_root=ROOT)
        self.assertFalse(st2["context_menu_enabled"])
        self.assertFalse(st2["autostart_enabled"])

        # Test direct quick-add fallback against an unreachable localhost port
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            note = tmp / "quick_note.md"
            note.write_text("# Quick Add\nLimit is 99 ms.\n", encoding="utf-8")
            cfg_file = tmp / "config.json"
            with patch.dict(
                os.environ,
                {
                    "RAG_CONFIG_FILE": str(cfg_file),
                    "RAG_INDEX_DIR": str(tmp / "index"),
                    "RAG_LOGS_DIR": str(tmp / "logs"),
                },
                clear=False,
            ):
                res = win_integration.quick_add_path(
                    note,
                    server_url="http://127.0.0.1:59999",
                    config_path=cfg_file,
                    embedder_factory=FakeEmbedder,
                )
            self.assertEqual(res["mode"], "direct")
            self.assertEqual(res["sync"]["indexed"], 1)

    def test_packaging_configs_present_and_valid(self):
        iss = ROOT / "packaging" / "windows" / "nullis.iss"
        spec = ROOT / "packaging" / "windows" / "nullis.spec"
        ico = ROOT / "packaging" / "windows" / "nullis.ico"
        tauri_conf = ROOT / "packaging" / "tauri" / "tauri.conf.json"
        tauri_pkg = ROOT / "packaging" / "tauri" / "package.json"
        cargo_toml = ROOT / "packaging" / "tauri" / "src-tauri" / "Cargo.toml"
        build_rs = ROOT / "packaging" / "tauri" / "src-tauri" / "build.rs"
        main_rs = ROOT / "packaging" / "tauri" / "src-tauri" / "src" / "main.rs"
        release_yml = ROOT / ".github" / "workflows" / "release.yml"
        signing_doc = ROOT / "docs" / "SIGNING_AND_RELEASE.md"

        for p in (iss, spec, ico, tauri_conf, tauri_pkg, cargo_toml, build_rs, main_rs, release_yml, signing_doc):
            self.assertTrue(p.exists(), f"Missing packaging artifact: {p}")

        conf = json.loads(tauri_conf.read_text(encoding="utf-8"))
        self.assertEqual(conf["productName"], "Nullis")
        self.assertEqual(conf["build"]["devUrl"], "http://127.0.0.1:8420")
        self.assertIn("PrivilegesRequired=lowest", iss.read_text(encoding="utf-8"))
        self.assertIn("Nullis", iss.read_text(encoding="utf-8"))

        rel_txt = release_yml.read_text(encoding="utf-8")
        self.assertIn("SHA256SUMS.txt", rel_txt)
        self.assertIn("azure/trusted-signing-action", rel_txt)
        self.assertIn("signpath/", rel_txt)
        self.assertIn("iscc", rel_txt)
        self.assertIn("tauri build", rel_txt)


class Phase9ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env_patcher = patch.dict(
            os.environ,
            {
                "RAG_INDEX_DIR": str(self.root / "index"),
                "RAG_LOGS_DIR": str(self.root / "logs"),
                "RAG_CONFIG_FILE": str(self.root / "config.json"),
                "RAG_PROVIDER": "ollama",
                "RAG_LLM_MODEL": "fake:4b",
                "RAG_EMBED_MODEL": "fake-embed",
            },
            clear=False,
        )
        self.env_patcher.start()
        runtime = ServerRuntime(
            config_path=self.root / "config.json",
            embedder_factory=FakeEmbedder,
            reranker_factory=FakeReranker,
            provider_factory=FakeProvider,
        )
        self.app = create_app(runtime=runtime, enable_watcher=False)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()
        self.env_patcher.stop()
        self.tmp.cleanup()

    def test_phase9_endpoints_and_audit_recording(self):
        # UI view module served cleanly
        js = self.client.get("/static/views/enterprise.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("registerEnterpriseView", js.text)

        # Templates list + activate
        tmpls = self.client.get("/api/templates").json()
        self.assertEqual(tmpls["active_template"], "general")
        act = self.client.post("/api/templates/activate", json={"template_id": "engineering"})
        self.assertEqual(act.status_code, 200)
        self.assertEqual(act.json()["active_template"], "engineering")

        # License status + activation (Ed25519 NULLIS2.* keypair)
        pair = generate_license_keypair()
        key = issue_license_key(
            "Acme Robotics",
            tier="pro",
            seats=3,
            private_key=pair["private_key"],
        )
        self.assertTrue(key.startswith("NULLIS2."))
        with patch.dict(os.environ, {"RAG_LICENSE_PUBLIC_KEY": pair["public_key"]}, clear=False):
            bad = self.client.post("/api/license", json={"license_key": "NULLIS2.bad.sig"})
            self.assertEqual(bad.status_code, 400)
            good = self.client.post("/api/license", json={"license_key": key})
            self.assertEqual(good.status_code, 200)
            self.assertEqual(good.json()["tier"], "pro")
            self.assertEqual(good.json()["algorithm"], "Ed25519")
            lic_get = self.client.get("/api/license").json()
            self.assertTrue(lic_get["has_key"])
            self.assertEqual(lic_get["org"], "Acme Robotics")

        # Windows integration API with FakeRegistry patched into win_integration
        fake_reg = FakeRegistry()
        with (
            patch.object(win_integration, "get_integration_status", side_effect=lambda: win_integration._resolve_backend(fake_reg) and {"supported": True, "context_menu_enabled": fake_reg.key_exists(r"Software\Classes\Directory\shell\Nullis\command"), "autostart_enabled": fake_reg.get_value(win_integration.RUN_KEY, win_integration.APP_NAME) is not None, "extensions": [".pdf"], "quick_add_command": "cmd", "autostart_command": "auto"}),
            patch.object(win_integration, "set_context_menu", side_effect=lambda enabled: fake_reg.set_value(r"Software\Classes\Directory\shell\Nullis\command", "", "cmd") if enabled else fake_reg.delete_tree(r"Software\Classes\Directory\shell\Nullis")),
            patch.object(win_integration, "set_autostart", side_effect=lambda enabled: fake_reg.set_value(win_integration.RUN_KEY, win_integration.APP_NAME, "auto") if enabled else fake_reg.delete_value(win_integration.RUN_KEY, win_integration.APP_NAME)),
        ):
            upd = self.client.post(
                "/api/system/integration",
                json={"context_menu": True, "autostart": True},
            )
            self.assertEqual(upd.status_code, 200)
            self.assertTrue(upd.json()["context_menu_enabled"])
            self.assertTrue(upd.json()["autostart_enabled"])

        # Auto-updater unconfigured repo check
        up = self.client.get("/api/updates/check").json()
        self.assertFalse(up["configured"])

        # Upload + chat should both write hash-chained audit records
        up_resp = self.client.post(
            "/api/workspaces/default/upload",
            files={"files": ("spec.md", b"# Spec\nMax payload is 128 MB.\n", "text/markdown")},
        )
        self.assertEqual(up_resp.status_code, 200)

        chat_resp = self.client.post("/api/chat", json={"question": "What is max payload?"})
        self.assertEqual(chat_resp.status_code, 200)

        audit = self.client.get("/api/audit?limit=20").json()
        self.assertTrue(audit["integrity"]["valid"])
        actions = {e["action"] for e in audit["events"]}
        self.assertTrue({"activate_template", "license_update", "upload", "chat"}.issubset(actions))

        verify = self.client.get("/api/audit/verify").json()
        self.assertTrue(verify["valid"])

        csv_exp = self.client.get("/api/audit/export?format=csv")
        self.assertEqual(csv_exp.status_code, 200)
        self.assertIn("entry_hash", csv_exp.text)

        json_exp = self.client.get("/api/audit/export?format=json")
        self.assertEqual(json_exp.status_code, 200)
        self.assertTrue(json_exp.json()["integrity"]["valid"])


if __name__ == "__main__":
    unittest.main()
