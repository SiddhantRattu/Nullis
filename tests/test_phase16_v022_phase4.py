"""Phase 16 tests: Nullis v0.2.2 Phase 4 (Ed25519 Art. 50 Provenance, Read-Only MCP, Safe GRPO/SEAL, FinBalance)."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.chat_store import ChatStore  # noqa: E402
from rag_agent.enterprise import AuditLog  # noqa: E402
from rag_agent.export import (  # noqa: E402
    export_thread_docx,
    export_thread_markdown,
    export_thread_pdf,
)
from rag_agent.finetune import (  # noqa: E402
    analyze_dataset_balance,
    build_finetune_bundle_zip,
)
from rag_agent.ingestion import ChunkRecord, DocumentMeta  # noqa: E402
from rag_agent.mcp_server import (  # noqa: E402
    LocalMCPServer,
    compute_tool_schema_pins,
    create_mcp_http_app,
    verify_tool_schema_pins,
)
from rag_agent.provenance import PROVENANCE_PREFIX, verify_exported_file  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from test_phase9 import FakeEmbedder, FakeProvider, FakeReranker  # noqa: E402


class Phase4V022Tests(unittest.TestCase):
    def test_eu_ai_act_ed25519_provenance_exports_and_tamper_detection(self) -> None:
        thread = {
            "title": "FY2025 Audit Memo",
            "workspace": "default",
            "model": "qwen3-4b",
            "updated_at": "2026-12-05T15:00:00Z",
            "messages": [
                {"role": "user", "content": "What was total revenue?"},
                {
                    "role": "assistant",
                    "content": "Total revenue reached $4,820 million [fy2025_10k_excerpt.md, p.1].",
                    "mode": "direct",
                    "top_rerank_score": 0.94,
                    "sources": [
                        {
                            "filename": "fy2025_10k_excerpt.md",
                            "page": 1,
                            "section": "Consolidated Financial Highlights",
                            "rerank_score": 0.94,
                        }
                    ],
                },
            ],
        }
        pmeta = {
            "workspace": "default",
            "model": "qwen3-4b",
            "source_hashes": {"fy2025_10k_excerpt.md": "abc123"},
            "citefix_support_rate": 1.0,
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key_dir = root / "keys"

            # 1) Markdown signed export + tamper detection
            md_path = root / "report.md"
            md_text = export_thread_markdown(
                thread,
                art50_footer=True,
                sign_provenance=True,
                provenance_meta=pmeta,
                key_dir=key_dir,
            )
            self.assertIn("EU AI Act Art. 50", md_text)
            self.assertIn(PROVENANCE_PREFIX, md_text)
            md_path.write_text(md_text, encoding="utf-8")
            self.assertTrue(verify_exported_file(md_path)["valid"])

            tampered_md = root / "report_tampered.md"
            tampered_md.write_text(md_text.replace("$4,820 million", "$9,999 million"), encoding="utf-8")
            tv = verify_exported_file(tampered_md)
            self.assertFalse(tv["valid"])
            self.assertTrue(tv["signature_valid"])
            self.assertFalse(tv["content_hash_valid"])

            # 2) DOCX signed export
            docx_path = root / "report.docx"
            docx_path.write_bytes(
                export_thread_docx(
                    thread,
                    art50_footer=True,
                    sign_provenance=True,
                    provenance_meta=pmeta,
                    key_dir=key_dir,
                )
            )
            self.assertTrue(verify_exported_file(docx_path)["valid"])

            # 3) PDF signed export
            pdf_path = root / "report.pdf"
            pdf_path.write_bytes(
                export_thread_pdf(
                    thread,
                    art50_footer=True,
                    sign_provenance=True,
                    provenance_meta=pmeta,
                    key_dir=key_dir,
                )
            )
            self.assertTrue(verify_exported_file(pdf_path)["valid"])

    def test_hardened_readonly_mcp_server_pins_audit_and_bearer_auth(self) -> None:
        pins = compute_tool_schema_pins()
        self.assertEqual(
            set(pins.keys()),
            {"search_documents", "exact_text_search", "query_table", "list_documents"},
        )
        self.assertTrue(verify_tool_schema_pins(pins))
        self.assertFalse(verify_tool_schema_pins({**pins, "list_documents": "0" * 64}))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_file = root / "ledger.csv"
            csv_file.write_text("item,amount\nWidget,120\n", encoding="utf-8")
            store = HybridStore(root / "index")
            audit = AuditLog(root / "audit.db")
            try:
                store.upsert_document(
                    DocumentMeta("d1", "ledger.csv", str(csv_file), "h1", 1, 1, "2026-12-05T00:00:00Z"),
                    [ChunkRecord("d1", "ledger.csv", 1, "Summary", 0, "ERR-MCP-42 Widget=120", "ERR-MCP-42 Widget=120")],
                    np.ones((1, 8), dtype=np.float32),
                )
                srv = LocalMCPServer(
                    store,
                    embedder_factory=lambda _cfg: FakeEmbedder(),
                    reranker_factory=lambda _cfg: FakeReranker(),
                    audit_log=audit,
                    workspace="default",
                )
                # tools/list includes OWASP MCP03 schema_sha256 pins
                tl = srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                tools = tl["result"]["tools"]
                self.assertEqual(len(tools), 4)
                self.assertEqual(tools[0]["_meta"]["schema_sha256"], pins[tools[0]["name"]])

                # Read-only calls work & write to audit.db
                call_list = srv.handle_rpc(
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_documents", "arguments": {}}}
                )
                self.assertFalse(call_list["result"]["isError"])
                self.assertIn("ledger.csv", call_list["result"]["content"][0]["text"])

                call_sql = srv.handle_rpc(
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "query_table", "arguments": {"sql": "SELECT SUM(amount) AS total FROM ledger"}}}
                )
                self.assertIn("120", call_sql["result"]["content"][0]["text"])

                # Mutating/unknown tool rejected (OWASP MCP02)
                bad_call = srv.handle_rpc(
                    {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "delete_workspace", "arguments": {}}}
                )
                self.assertEqual(bad_call["error"]["code"], -32601)
                self.assertTrue(audit.verify_chain()["valid"])
                self.assertGreaterEqual(len(audit.list_events(action="mcp_tool_call")), 3)

                # Stateless HTTP enforces Bearer token
                mcp_http = create_mcp_http_app(srv, bearer_token="secret_mcp_tok_123")
                with TestClient(mcp_http) as client:
                    self.assertEqual(client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}).status_code, 401)
                    self.assertEqual(
                        client.post(
                            "/mcp",
                            headers={"Authorization": "Bearer wrong_token"},
                            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                        ).status_code,
                        401,
                    )
                    ok = client.post(
                        "/mcp",
                        headers={"Authorization": "Bearer secret_mcp_tok_123"},
                        json={"jsonrpc": "2.0", "id": 5, "method": "tools/list"},
                    )
                    self.assertEqual(ok.status_code, 200)
                    self.assertEqual(len(ok.json()["result"]["tools"]), 4)
            finally:
                audit.close()
                store.close()

    def test_safe_finetune_grpo_default_seal_decontam_pii_scrub_and_balance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cs = ChatStore(root / "chats.db")
            try:
                tid = cs.create_thread(workspace="default", model="qwen3-4b")["thread_id"]
                cs.add_message(tid, "user", "What is John's contact email alice@secret.com?")
                mid1 = cs.add_message(
                    tid,
                    "assistant",
                    "Contact is alice@secret.com and SSN 123-45-6789.",
                    sources=[{"filename": "hr.pdf", "page": 1, "section": "Contacts"}],
                )["msg_id"]
                cs.set_feedback(mid1, 1)

                # Benchmark question overlapping financebench_sample.json must be decontaminated
                cs.add_message(tid, "user", "What was long-term debt as of December 31, 2025?")
                mid2 = cs.add_message(tid, "assistant", "Long-term debt was $1,150 million.")["msg_id"]
                cs.set_feedback(mid2, 1)

                # 2 more factual examples so refusal share stays 0% -> triggers restraint warning
                for idx in range(2):
                    cs.add_message(tid, "user", f"Custom policy check {idx}?")
                    mx = cs.add_message(tid, "assistant", f"Custom policy answer {idx} [policy.pdf, p.1].")["msg_id"]
                    cs.set_feedback(mx, 1)

                zip_bytes, stats = build_finetune_bundle_zip(cs, root / "logs")
                self.assertEqual(stats["mode"], "grpo")
                self.assertEqual(stats["decontaminated_count"], 1)
                self.assertGreaterEqual(stats["pii_scrubbed_count"], 3)
                self.assertTrue(stats["balance_report"]["warnings"])
                self.assertEqual(stats["seal_count"], stats["sft_count"])

                with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                    names = set(zf.namelist())
                    self.assertIn("seal_study_edits.jsonl", names)
                    grpo_txt = zf.read("grpo_dataset.jsonl").decode("utf-8")
                    self.assertNotIn("alice@secret.com", grpo_txt)
                    self.assertNotIn("123-45-6789", grpo_txt)
                    self.assertNotIn("December 31, 2025", grpo_txt)
                    nb = zf.read("unsloth_finetune.ipynb").decode("utf-8")
                    self.assertIn("verifiable_composite_reward", nb)
                    nb_obj = json.loads(nb)
                    all_src = "\n".join("".join(c.get("source") or []) for c in nb_obj["cells"])
                    self.assertIn('TRAINING_MODE = "grpo"', all_src)

                bal = analyze_dataset_balance(
                    [
                        {"messages": [{"role": "assistant", "content": "Answer [a.pdf, p.1]."}]},
                        {"messages": [{"role": "assistant", "content": "Could you clarify which contract?"}]},
                        {"messages": [{"role": "assistant", "content": "Not found in indexed documents."}]},
                    ]
                )
                self.assertEqual(bal["warnings"], [])
            finally:
                cs.close()

    def test_finbalance_fixture_output_path_map_and_signing_docs(self) -> None:
        finbalance = json.loads((ROOT / "eval" / "finbalance_sample.json").read_text(encoding="utf-8"))
        self.assertEqual(len(finbalance["questions"]), 3)
        signing_doc = (ROOT / "docs" / "SIGNING_AND_RELEASE.md").read_text(encoding="utf-8")
        self.assertIn("Azure Artifact Signing", signing_doc)
        self.assertIn(".NET 8", signing_doc)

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
                    sets_res = client.get("/api/eval/sets")
                    self.assertEqual(sets_res.status_code, 200)
                    self.assertTrue(any("finbalance_sample.json" in s for s in sets_res.json()["sets"]))

                    opm = client.get("/api/compliance/output-path-map")
                    self.assertEqual(opm.status_code, 200)
                    body = opm.json()
                    self.assertEqual(body["schema"], "nullis.output-path-map.v1")
                    self.assertIn("Ed25519", body["verification_note"])

    def test_benchmark_performance_endpoint_guide_view_and_docs(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("## Verified Benchmark Results (`v0.2.2`)", readme)
        self.assertIn("## User Guide", readme)
        self.assertIn("eval/results_performance.json", readme)

        guide_doc = (ROOT / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
        self.assertIn("# Nullis User Guide (`v0.2.5`)", guide_doc)
        self.assertIn("Nullis Geo", guide_doc)
        self.assertIn("verify-export", guide_doc)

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
                    perf = client.get("/api/eval/performance")
                    self.assertEqual(perf.status_code, 200)
                    pdata = perf.json()
                    self.assertTrue(pdata.get("available"))
                    self.assertEqual(pdata["metadata"]["version"], "0.2.2")
                    self.assertIn("quantized_shortlist_cascade", pdata["engine_microbenchmarks"])
                    self.assertIn("citefix_trust_calibration", pdata["engine_microbenchmarks"])

                    sets_res = client.get("/api/eval/sets")
                    self.assertEqual(sets_res.status_code, 200)
                    self.assertFalse(any("results_performance.json" in s for s in sets_res.json()["sets"]))

                    guide_js = client.get("/static/views/guide.js")
                    self.assertEqual(guide_js.status_code, 200)
                    self.assertIn("export function registerGuideView()", guide_js.text)
                    self.assertNotIn("devOnly: true", guide_js.text)

                    main_js = client.get("/static/main.js")
                    self.assertEqual(main_js.status_code, 200)
                    self.assertIn("registerGuideView", main_js.text)

                    bench_js = client.get("/static/views/benchmarks.js")
                    self.assertEqual(bench_js.status_code, 200)
                    self.assertIn("/api/eval/performance", bench_js.text)

    def test_general_mode_friendly_labels_empty_state_and_mode_aware_guide(self) -> None:
        ui_dir = ROOT / "src" / "rag_agent" / "ui"
        index_html = (ui_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn('<span class="general-only">Private Local AI</span>', index_html)
        self.assertIn('<span class="dev-only">Local Hybrid RAG</span>', index_html)

        main_js = (ui_dir / "main.js").read_text(encoding="utf-8")
        self.assertIn("function resolveViewLabel", main_js)
        self.assertIn("generalLabel", main_js)
        self.assertIn("AI Ready", main_js)

        kb_js = (ui_dir / "views" / "knowledge.js").read_text(encoding="utf-8")
        self.assertIn('generalLabel: "My Files"', kb_js)
        models_js = (ui_dir / "views" / "models.js").read_text(encoding="utf-8")
        self.assertIn('generalLabel: "AI Models"', models_js)
        extract_js = (ui_dir / "views" / "extract.js").read_text(encoding="utf-8")
        self.assertIn('generalLabel: "Extract to Table"', extract_js)

        chat_js = (ui_dir / "views" / "chat.js").read_text(encoding="utf-8")
        self.assertIn("Ask My Files", chat_js)
        self.assertIn("Verified in your files", chat_js)
        self.assertIn("btn-empty-pick-model", chat_js)

        guide_js = (ui_dir / "views" / "guide.js").read_text(encoding="utf-8")
        self.assertIn('on("ui:mode-changed"', guide_js)
        self.assertIn("visibleSections()", guide_js)

    def test_chat_store_same_timestamp_pairs_preceding_user(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch("rag_agent.chat_store._utc_now", return_value="2026-12-13T22:00:00+00:00"):
                cs = ChatStore(Path(tmp) / "chats.db")
                try:
                    tid = cs.create_thread(workspace="default", model="qwen3-4b")["thread_id"]
                    for q, a in (("Q1", "A1"), ("Q2", "A2"), ("Q3", "A3")):
                        cs.add_message(tid, "user", q)
                        mid = cs.add_message(tid, "assistant", a)["msg_id"]
                        cs.set_feedback(mid, 1)
                        cs.set_bookmark(mid, True)

                    fb_recs = cs.list_feedback_records()
                    self.assertEqual([(r["question"], r["content"]) for r in fb_recs], [("Q1", "A1"), ("Q2", "A2"), ("Q3", "A3")])
                    self.assertTrue(all("_msg_rowid" not in r for r in fb_recs))

                    bm_recs = cs.list_bookmarks()
                    self.assertEqual({r["content"]: r["question"] for r in bm_recs}, {"A1": "Q1", "A2": "Q2", "A3": "Q3"})
                    self.assertTrue(all("_msg_rowid" not in r for r in bm_recs))
                finally:
                    cs.close()


if __name__ == "__main__":
    unittest.main()
