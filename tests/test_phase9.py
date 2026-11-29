"""Offline tests for Phase 9 (Community Core, Plugin Hooks, Windows Shell Integration, Auto-Updater & Packaging)."""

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
    export_audit_log_report,
    generate_license_keypair,
    get_template,
    issue_license_key,
    list_templates,
    verify_license_key,
)
from rag_agent.ingestion import sync_paths
from rag_agent.plugins import ProFeatureRequiredError, set_pro_plugin_override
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

        return (
            np.vstack([self._vec(t) for t in texts])
            if texts
            else np.zeros((0, self.DIM), dtype=np.float32)
        )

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
                capabilities=ModelCapabilities(
                    tools=False, thinking=False, context_length=8192
                ),
            )
        ]

    def get_capabilities(self, model: str):
        return ModelCapabilities(tools=False, thinking=False, context_length=8192)

    def chat(
        self, model, messages, *, tools=None, temperature=0.1, num_ctx=8192, think=True
    ):
        if messages and messages[0]["role"] == "system":
            self.seen_system_prompts.append(messages[0]["content"])
        return ChatResponse(content="Max payload is 128 MB [spec.md, p.1].", thinking="")

    def stream_chat(
        self, model, messages, *, tools=None, temperature=0.1, num_ctx=8192, think=True
    ):
        if messages and messages[0]["role"] == "system":
            self.seen_system_prompts.append(messages[0]["content"])
        yield StreamChunk(kind="token", text="Answer with [spec.md, p.1].")


class FakeProPlugin:
    """In-repo mock Pro plugin used solely to verify extension & gating hooks in CI."""

    _VALID_KEY = "NULLIS2.mock_pro_key.mock_sig"

    def list_pro_templates(self):
        return [
            {
                "id": "legal",
                "name": "Legal & Contract Review",
                "category": "Legal",
                "tier": "pro",
                "description": "Mock legal pack for plugin interface testing.",
                "system_prompt_addendum": "Domain focus (Legal): Cite clauses verbatim.",
                "extract_fields": ["governing_law", "liability_cap"],
                "extract_instructions": "Quote clause numbers.",
                "sample_prompts": [],
            }
        ]

    def verify_license(
        self, key: str, *, public_key: str | None = None, today: date | None = None
    ):
        del public_key, today
        if key == self._VALID_KEY:
            return {
                "valid": True,
                "tier": "pro",
                "label": "Pro Workstation",
                "org": "Mock Pro Buyer",
                "seats": 3,
                "expires": None,
                "features": ["vertical_templates_pro", "audit_compliance_export"],
                "algorithm": "Ed25519",
                "error": None,
            }
        if not key.strip():
            return {
                "valid": True,
                "tier": "community",
                "label": "Community (Apache-2.0)",
                "org": "Open Source Community",
                "seats": 1,
                "expires": None,
                "features": ["hybrid_rag"],
                "algorithm": "Ed25519",
                "error": None,
            }
        return {
            "valid": False,
            "tier": "community",
            "label": "Community (Apache-2.0)",
            "org": "",
            "seats": 1,
            "expires": None,
            "features": ["hybrid_rag"],
            "algorithm": "Ed25519",
            "error": "Invalid license key.",
        }

    def has_feature(
        self,
        feature: str,
        key: str,
        *,
        public_key: str | None = None,
        today: date | None = None,
    ) -> bool:
        info = self.verify_license(key, public_key=public_key, today=today)
        return bool(info["valid"] and feature in info["features"])

    def generate_keypair(self):
        return {"public_key": "pub", "private_key": "priv"}

    def issue_license(
        self, org, *, tier="pro", seats=1, expires=None, private_key=None
    ):
        return self._VALID_KEY

    def export_audit_csv(self, audit_log: AuditLog) -> str:
        lines = ["id,action,entry_hash"]
        for ev in audit_log.iter_events_asc():
            lines.append(f"{ev['id']},{ev['action']},{ev['entry_hash']}")
        return "\n".join(lines) + "\n"

    def export_audit_json(self, audit_log: AuditLog) -> str:
        return json.dumps(
            {
                "integrity": audit_log.verify_chain(),
                "events": audit_log.iter_events_asc(),
            }
        )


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
    def tearDown(self) -> None:
        set_pro_plugin_override(None)

    def test_community_templates_only_and_plugin_prompt_injection(self):
        with patch.dict(os.environ, {"NULLIS_DISABLE_PRO_PLUGIN": "1"}, clear=False):
            templates = list_templates()
            ids = {t["id"] for t in templates}
            self.assertEqual(ids, {"general", "engineering"})

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                doc = tmp / "spec.md"
                doc.write_text("# Limits\nMax payload is 128 MB.\n", encoding="utf-8")
                cfg = RagConfig(
                    index_dir=tmp / "index",
                    logs_dir=tmp / "logs",
                    config_file=tmp / "config.json",
                    active_template="engineering",
                )
                cfg.ensure_dirs()
                store = HybridStore(cfg.index_dir / "workspaces" / "default" / "store.db")
                try:
                    sync_paths([doc], store, FakeEmbedder(), cfg)
                    provider = FakeProvider()
                    agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), provider)
                    agent.ask("What is the payload limit?", log_trace=False)
                    self.assertTrue(provider.seen_system_prompts)
                    self.assertIn("Domain focus (Engineering)", provider.seen_system_prompts[0])
                finally:
                    store.close()

        # Verify Pro plugin extension unlocks Pro templates only when licensed
        set_pro_plugin_override(FakeProPlugin())
        all_ids = {t["id"] for t in list_templates("")}
        self.assertEqual(all_ids, {"general", "engineering", "legal"})
        with self.assertRaises(ProFeatureRequiredError):
            get_template("legal", license_key="", enforce_license=True)
        legal = get_template(
            "legal",
            license_key=FakeProPlugin._VALID_KEY,
            enforce_license=True,
        )
        self.assertEqual(legal["id"], "legal")
        self.assertIn("governing_law", legal["extract_fields"])

    def test_community_license_and_pro_plugin_gate(self):
        with patch.dict(os.environ, {"NULLIS_DISABLE_PRO_PLUGIN": "1"}, clear=False):
            comm = verify_license_key("")
            self.assertTrue(comm["valid"])
            self.assertEqual(comm["tier"], "community")
            self.assertFalse(comm["pro_installed"])

            rejected = verify_license_key("NULLIS2.some.key")
            self.assertFalse(rejected["valid"])
            self.assertFalse(rejected["pro_installed"])

            with self.assertRaises(ProFeatureRequiredError):
                generate_license_keypair()
            with self.assertRaises(ProFeatureRequiredError):
                issue_license_key("Acme Legal LLP", tier="pro")

    def test_audit_log_hash_chain_tamper_detection_and_export_gate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log = AuditLog(Path(tmpdir) / "audit.db")
            try:
                e1 = log.record("upload", workspace="default", details={"files": ["a.pdf"]})
                e2 = log.record("chat", workspace="default", details={"model": "qwen3.5:4b"})
                self.assertEqual(e2["prev_hash"], e1["entry_hash"])
                check = log.verify_chain()
                self.assertTrue(check["valid"])
                self.assertEqual(check["total_events"], 2)
                self.assertEqual(len(log.iter_events_asc()), 2)

                with patch.dict(os.environ, {"NULLIS_DISABLE_PRO_PLUGIN": "1"}, clear=False):
                    with self.assertRaises(ProFeatureRequiredError):
                        export_audit_log_report(log, "csv", license_key="")

                set_pro_plugin_override(FakeProPlugin())
                with self.assertRaises(ProFeatureRequiredError):
                    export_audit_log_report(log, "csv", license_key="")
                csv_out = export_audit_log_report(
                    log, "csv", license_key=FakeProPlugin._VALID_KEY
                )
                self.assertIn("entry_hash", csv_out)
                json_out = json.loads(
                    export_audit_log_report(
                        log, "json", license_key=FakeProPlugin._VALID_KEY
                    )
                )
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
                set_pro_plugin_override(None)
                log.close()


class Phase9WindowsAndPackagingTests(unittest.TestCase):
    def test_registry_integration_and_quick_add(self):
        reg = FakeRegistry()
        st0 = win_integration.get_integration_status(registry=reg, project_root=ROOT)
        self.assertTrue(st0["supported"])
        self.assertFalse(st0["context_menu_enabled"])
        self.assertFalse(st0["autostart_enabled"])

        win_integration.set_context_menu(True, registry=reg, project_root=ROOT)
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
        self.assertIn("iscc", rel_txt)
        self.assertIn("tauri build", rel_txt)


class Phase9ApiTests(unittest.TestCase):
    def setUp(self):
        set_pro_plugin_override(None)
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
                "NULLIS_DISABLE_PRO_PLUGIN": "1",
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
        set_pro_plugin_override(None)
        self.client.close()
        self.env_patcher.stop()
        self.tmp.cleanup()

    def test_phase9_endpoints_and_audit_recording(self):
        js = self.client.get("/static/views/enterprise.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("registerEnterpriseView", js.text)

        # Community mode: only Community templates and no audit compliance export
        tmpls = self.client.get("/api/templates").json()
        self.assertFalse(tmpls["pro_installed"])
        self.assertEqual(tmpls["active_template"], "general")
        act = self.client.post("/api/templates/activate", json={"template_id": "engineering"})
        self.assertEqual(act.status_code, 200)
        self.assertEqual(act.json()["active_template"], "engineering")

        comm_exp = self.client.get("/api/audit/export?format=csv")
        self.assertEqual(comm_exp.status_code, 403)

        # Now mount FakeProPlugin to verify runtime Pro gating + unlocking end-to-end
        set_pro_plugin_override(FakeProPlugin())
        tmpls_pro = self.client.get("/api/templates").json()
        self.assertTrue(tmpls_pro["pro_installed"])
        locked_legal = self.client.post("/api/templates/activate", json={"template_id": "legal"})
        self.assertEqual(locked_legal.status_code, 403)
        locked_exp = self.client.get("/api/audit/export?format=csv")
        self.assertEqual(locked_exp.status_code, 403)

        bad_lic = self.client.post("/api/license", json={"license_key": "NULLIS2.bad.sig"})
        self.assertEqual(bad_lic.status_code, 400)
        good_lic = self.client.post(
            "/api/license", json={"license_key": FakeProPlugin._VALID_KEY}
        )
        self.assertEqual(good_lic.status_code, 200)
        self.assertEqual(good_lic.json()["tier"], "pro")

        unlocked_legal = self.client.post("/api/templates/activate", json={"template_id": "legal"})
        self.assertEqual(unlocked_legal.status_code, 200)

        fake_reg = FakeRegistry()
        with (
            patch.object(
                win_integration,
                "get_integration_status",
                side_effect=lambda: win_integration._resolve_backend(fake_reg)
                and {
                    "supported": True,
                    "context_menu_enabled": fake_reg.key_exists(
                        r"Software\Classes\Directory\shell\Nullis\command"
                    ),
                    "autostart_enabled": fake_reg.get_value(
                        win_integration.RUN_KEY, win_integration.APP_NAME
                    )
                    is not None,
                    "extensions": [".pdf"],
                    "quick_add_command": "cmd",
                    "autostart_command": "auto",
                },
            ),
            patch.object(
                win_integration,
                "set_context_menu",
                side_effect=lambda enabled: fake_reg.set_value(
                    r"Software\Classes\Directory\shell\Nullis\command", "", "cmd"
                )
                if enabled
                else fake_reg.delete_tree(r"Software\Classes\Directory\shell\Nullis"),
            ),
            patch.object(
                win_integration,
                "set_autostart",
                side_effect=lambda enabled: fake_reg.set_value(
                    win_integration.RUN_KEY, win_integration.APP_NAME, "auto"
                )
                if enabled
                else fake_reg.delete_value(
                    win_integration.RUN_KEY, win_integration.APP_NAME
                ),
            ),
        ):
            upd = self.client.post(
                "/api/system/integration",
                json={"context_menu": True, "autostart": True},
            )
            self.assertEqual(upd.status_code, 200)
            self.assertTrue(upd.json()["context_menu_enabled"])
            self.assertTrue(upd.json()["autostart_enabled"])

        up = self.client.get("/api/updates/check").json()
        self.assertFalse(up["configured"])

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

    def test_plugin_extension_hooks_routes_ui_policy_and_interceptors(self):
        # 1. Community mode: clean no-op defaults on /api/plugins
        comm_plugins = self.client.get("/api/plugins")
        self.assertEqual(comm_plugins.status_code, 200)
        self.assertFalse(comm_plugins.json()["pro_installed"])
        self.assertEqual(comm_plugins.json()["ui_modules"], [])
        self.assertEqual(comm_plugins.json()["policy"]["locked_settings"], {})

        # 2. Stub Pro plugin implementing all 5 extension hooks
        class _ExtendedFakePlugin:
            def register_routes(self, app, _runtime):
                @app.get("/api/pro/ping")
                def _ping():
                    return {"pong": True}

                return ["/api/pro/ping"]

            def register_ui_modules(self):
                return [
                    {
                        "id": "custom-hub",
                        "label": "Custom Hub",
                        "slot": "sidebar",
                        "module_url": "/api/pro/ui/hub.js",
                    },
                    {
                        "id": "custom-settings",
                        "label": "Custom Settings",
                        "slot": "settings",
                        "module_url": "/static/views/enterprise.js",
                    },
                    {
                        "id": "evil-external",
                        "label": "Blocked External",
                        "slot": "sidebar",
                        "module_url": "https://evil.example/payload.js",
                    },
                ]

            def get_policy_overrides(self, _config=None):
                return {
                    "locked_settings": {"enable_web_search": False},
                    "allowed_models": ["fake:4b"],
                    "source": "memory-policy",
                }

            def before_llm_request(self, messages, _context):
                updated = [dict(m) for m in messages]
                if updated and updated[-1].get("role") == "user":
                    updated[-1]["content"] = f"{updated[-1]['content']} [HOOKED_LLM]"
                return updated, {"hooked": True}

            def before_export(self, payload, _context):
                out = dict(payload)
                out["compliance_banner"] = "BANNER-TEST"
                out["compliance_footer"] = "FOOTER-TEST"
                return out

        class _CapturingProvider(FakeProvider):
            def __init__(self, config=None):
                super().__init__(config)
                self.seen_messages: list[list[dict]] = []

            def chat(self, model, messages, *, tools=None, temperature=0.1, num_ctx=8192, think=True):
                self.seen_messages.append([dict(m) for m in messages])
                return super().chat(
                    model, messages, tools=tools, temperature=temperature, num_ctx=num_ctx, think=think
                )

        set_pro_plugin_override(_ExtendedFakePlugin())
        with patch.dict(os.environ, {"NULLIS_DISABLE_PRO_PLUGIN": "0"}, clear=False):
            os.environ.pop("NULLIS_DISABLE_PRO_PLUGIN", None)
            rt = ServerRuntime(
                config_path=self.root / "config_hooks.json",
                embedder_factory=FakeEmbedder,
                reranker_factory=FakeReranker,
                provider_factory=_CapturingProvider,
            )
            ext_app = create_app(runtime=rt, enable_watcher=False)
            with TestClient(ext_app) as c:
                p_info = c.get("/api/plugins").json()
                self.assertTrue(p_info["pro_installed"])
                # Untrusted external URL must be filtered out
                self.assertEqual([m["id"] for m in p_info["ui_modules"]], ["custom-hub", "custom-settings"])
                self.assertEqual(p_info["policy"]["allowed_models"], ["fake:4b"])

                self.assertEqual(c.get("/api/pro/ping").json(), {"pong": True})

                eff = c.get("/api/settings").json()
                self.assertIn("enable_web_search", eff["policy_locked_keys"])
                self.assertEqual(eff["policy_allowed_models"], ["fake:4b"])

                self.assertEqual(c.patch("/api/settings", json={"enable_web_search": True}).status_code, 403)
                self.assertEqual(c.patch("/api/settings", json={"llm_model": "other:70b"}).status_code, 403)
                self.assertEqual(c.patch("/api/settings", json={"temperature": 0.2}).status_code, 200)

                # Agent invokes before_llm_request before sending messages to provider
                cfg = rt.load_config()
                store = rt.open_store(cfg, "default")
                try:
                    prov = _CapturingProvider()
                    agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), prov)
                    agent.ask("Hello hooks", log_trace=False, assistant_mode="general")
                    self.assertIn("[HOOKED_LLM]", prov.seen_messages[0][-1]["content"])
                finally:
                    store.close()

                # Thread export invokes before_export banner/footer stamping
                chat_res = c.post("/api/chat", json={"question": "Test export hook?", "assistant_mode": "general"})
                self.assertEqual(chat_res.status_code, 200)
                tid = chat_res.json()["thread_id"]
                exp = c.get(f"/api/threads/{tid}/export?format=md")
                self.assertEqual(exp.status_code, 200)
                self.assertIn("BANNER-TEST", exp.text)
                self.assertIn("FOOTER-TEST", exp.text)


if __name__ == "__main__":
    unittest.main()
