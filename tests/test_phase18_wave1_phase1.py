"""Wave 1 Phase 1 tests: CiteFix Auto-Attribution, Smart Auto-Scope, doc_ids scoping, and Live Progress Steps."""

from __future__ import annotations

import json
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

from rag_agent.agent import RagAgent  # noqa: E402
from rag_agent.citefix import attach_missing_citations, verify_citations  # noqa: E402
from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.ingestion import sync_paths  # noqa: E402
from rag_agent.providers.base import ChatResponse, ModelCapabilities, StreamChunk  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from rag_agent.workspaces import WorkspaceManager  # noqa: E402
from test_phase1 import FakeReranker as LexicalFakeReranker  # noqa: E402
from test_phase9 import FakeEmbedder  # noqa: E402


class _UncitedDirectProvider:
    name = "fake"

    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.seen_messages: list[list[dict]] = []

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        self.seen_messages.append(list(messages))
        return ChatResponse(content=self.reply_text, thinking="")

    def stream_chat(self, model: str, messages: list[dict], **kwargs):
        self.seen_messages.append(list(messages))
        yield StreamChunk(kind="token", text=self.reply_text)


class _ToolCapableDirectProvider(_UncitedDirectProvider):
    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=True, thinking=False, vision=False, context_length=8192)


class Wave1Phase1Tests(unittest.TestCase):
    def test_attach_missing_citations_and_three_rubric_verify(self) -> None:
        sources = [
            {
                "filename": "lease_2026.pdf",
                "page": 2,
                "text": "Tenants may keep up to 2 domestic cats after paying a $250 pet deposit. Late rent incurs fee ERR-RENT-402.",
                "contextual_text": "[lease_2026.pdf p.2] Tenants may keep up to 2 domestic cats after paying a $250 pet deposit. Late rent incurs fee ERR-RENT-402.",
            },
            {
                "filename": "budget_notes.md",
                "page": 1,
                "text": "Monthly trash valet service costs $35 and covers weekly pickup.",
                "contextual_text": "[budget_notes.md p.1] Monthly trash valet service costs $35 and covers weekly pickup.",
            },
        ]

        raw_answer = (
            "## Pet Rules\n\n"
            "Tenants may keep up to 2 domestic cats after paying a $250 pet deposit. "
            "Monthly trash valet service costs $35 for weekly pickup.\n\n"
            "Late payment triggers code ERR-999-MISSING with a $999 penalty.\n\n"
            "Parking fee rules are not found in the provided documents.\n\n"
            "Already cited claim [lease_2026.pdf, p.2].\n\n"
            "```text\n"
            "Tenants may keep up to 2 domestic cats without citation inside code fences.\n"
            "```"
        )

        reranker = LexicalFakeReranker()
        attributed, meta = attach_missing_citations(raw_answer, sources, reranker=reranker)
        self.assertEqual(meta["attached_count"], 2)
        self.assertIn("deposit [lease_2026.pdf, p.2].", attributed)
        self.assertIn("pickup [budget_notes.md, p.1].", attributed)
        # Conflicting number ($999) & missing code (ERR-999-MISSING) must never be auto-cited
        self.assertIn("ERR-999-MISSING with a $999 penalty.", attributed)
        self.assertNotIn("ERR-999-MISSING with a $999 penalty [", attributed)
        # Refusal sentence & code fence preserved uncited
        self.assertNotIn("not found in the provided documents [", attributed)
        self.assertNotIn("without citation inside code fences [", attributed)

        rubric_res = verify_citations(attributed, sources, reranker=reranker)
        self.assertGreaterEqual(rubric_res["supported_count"], 3)
        self.assertEqual(rubric_res["rubric"]["retrieval_join_rate"], 1.0)
        self.assertEqual(rubric_res["rubric"]["uncited_factual_count"], 1)

        # Hallucinated page missing from retrieved trace is flagged by retrieval-log join check
        bad_cite = verify_citations("Tenants pay a $250 pet deposit [lease_2026.pdf, p.99].", sources)
        self.assertEqual(bad_cite["claims"][0]["status"], "missing_source")
        self.assertEqual(bad_cite["rubric"]["retrieval_join_rate"], 0.0)

    def test_smart_auto_scope_doc_ids_scoping_and_live_progress_endpoints(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            idx_dir = root / "index"
            cfg_file = root / "config.json"
            docs_dir = root / "docs"
            docs_dir.mkdir(parents=True, exist_ok=True)

            lease_file = docs_dir / "apartment_lease.txt"
            lease_file.write_text(
                "Residential Apartment Lease Agreement.\n"
                "Section 1: Monthly rent is $1,850 due on the first day of each month.\n"
                "Section 2: Pet addendum allows small dogs with a $300 refundable deposit.\n",
                encoding="utf-8",
            )
            manual_file = docs_dir / "router_manual.txt"
            manual_file.write_text(
                "Office WiFi Router Admin Guide.\n"
                "Default administration portal port is 8443 over local HTTPS.\n",
                encoding="utf-8",
            )

            with patch.dict(
                os.environ,
                {
                    "RAG_CONFIG_FILE": str(cfg_file),
                    "RAG_INDEX_DIR": str(idx_dir),
                    "RAG_LOGS_DIR": str(root / "logs"),
                },
                clear=False,
            ):
                cfg = RagConfig.load(config_file=cfg_file)
                cfg.rag_mode = "direct"
                ws_dir = WorkspaceManager(idx_dir).create_workspace("default")
                store = HybridStore(ws_dir)
                try:
                    sync_paths([lease_file, manual_file], store, FakeEmbedder(), cfg)
                    docs = {d["filename"]: d["doc_id"] for d in store.list_documents()}
                    lease_id = docs["apartment_lease.txt"]
                    manual_id = docs["router_manual.txt"]

                    # Store-level doc_ids scoping isolates search strictly to selected file
                    scoped_hits = store.hybrid_search(
                        "port administration rent",
                        FakeEmbedder().embed_query("port administration rent"),
                        doc_ids=[lease_id],
                    )
                    self.assertTrue(scoped_hits)
                    self.assertTrue(all(h["doc_id"] == lease_id for h in scoped_hits))

                    # Agent auto-attribution + Smart Auto-Scope for summary prompt (even with tools enabled)
                    tool_prov = _ToolCapableDirectProvider(
                        "Monthly rent is $1,850 and small dogs require a $300 refundable deposit."
                    )
                    cfg.rag_mode = "auto"
                    agent = RagAgent(cfg, store, FakeEmbedder(), LexicalFakeReranker(), tool_prov)
                    res_sum = agent.ask(
                        "Summarize this document",
                        doc_ids=[lease_id],
                        log_trace=False,
                    )
                    self.assertTrue(res_sum.auto_scoped)
                    self.assertEqual(res_sum.auto_attributed_count, 1)
                    self.assertIn("[apartment_lease.txt, p.1]", res_sum.answer)
                    self.assertTrue(all(c["doc_id"] == lease_id for c in res_sum.retrieved_chunks))
                    self.assertEqual(res_sum.progress_steps[0]["id"], "autoscope")

                    # Pinpoint query stays in normal hybrid+rerank path (auto_scoped=False)
                    pin_prov = _UncitedDirectProvider(
                        "The administration portal listens on port 8443 over local HTTPS."
                    )
                    cfg.rag_mode = "direct"
                    pin_agent = RagAgent(cfg, store, FakeEmbedder(), LexicalFakeReranker(), pin_prov)
                    res_pin = pin_agent.ask(
                        "What is the router port number?",
                        doc_ids=[manual_id],
                        log_trace=False,
                    )
                    self.assertFalse(res_pin.auto_scoped)
                    self.assertEqual(res_pin.auto_attributed_count, 1)
                    self.assertIn("[router_manual.txt, p.1]", res_pin.answer)
                    step_ids = [s["id"] for s in res_pin.progress_steps]
                    self.assertEqual(step_ids, ["search", "rerank", "verify"])
                finally:
                    store.close()

                # HTTP API /api/chat and /api/chat/stream expose doc_ids, progress_steps, auto_attributed_count
                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: LexicalFakeReranker(),
                    provider_factory=lambda _c: _UncitedDirectProvider(
                        "Default administration portal port is 8443 over local HTTPS."
                    ),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    r_chat = client.post(
                        "/api/chat",
                        json={
                            "question": "What is the admin port?",
                            "workspace": "default",
                            "rag_mode": "direct",
                            "doc_ids": [manual_id],
                        },
                    )
                    self.assertEqual(r_chat.status_code, 200, r_chat.text)
                    data = r_chat.json()
                    self.assertEqual(data["auto_attributed_count"], 1)
                    self.assertIn("[router_manual.txt, p.1]", data["answer"])
                    self.assertTrue(data["progress_steps"])
                    self.assertEqual(data["citation_verification"]["rubric"]["retrieval_join_rate"], 1.0)

                    r_stream = client.post(
                        "/api/chat/stream",
                        json={
                            "question": "What is the admin port?",
                            "workspace": "default",
                            "rag_mode": "direct",
                            "doc_ids": [manual_id],
                        },
                    )
                    self.assertEqual(r_stream.status_code, 200)
                    events = []
                    for block in r_stream.text.strip().split("\n\n"):
                        lines = block.splitlines()
                        ev_l = next((l[6:].strip() for l in lines if l.startswith("event:")), None)
                        dt_l = next((l[5:].strip() for l in lines if l.startswith("data:")), None)
                        if ev_l and dt_l:
                            events.append((ev_l, json.loads(dt_l)))
                    status_steps = [p["step"] for ev, p in events if ev == "status" and "step" in p]
                    self.assertTrue(status_steps)
                    done_payload = next(p for ev, p in events if ev == "done")
                    self.assertEqual(done_payload["auto_attributed_count"], 1)
                    self.assertIn("[router_manual.txt, p.1]", done_payload["answer"])
                    self.assertTrue(done_payload["progress_steps"])

                    # Empty doc_ids=[] with an attached file answers from attachment ONLY (zero workspace leak)
                    r_empty_att = client.post(
                        "/api/chat",
                        json={
                            "question": "Summarize the attached document.",
                            "workspace": "default",
                            "rag_mode": "direct",
                            "doc_ids": [],
                            "attachments": [
                                {
                                    "id": "att_ml",
                                    "kind": "document",
                                    "filename": "ml_intro.pdf",
                                    "page_count": 1,
                                    "text": "Machine learning powers classification and time series forecasting.",
                                }
                            ],
                        },
                    )
                    self.assertEqual(r_empty_att.status_code, 200, r_empty_att.text)
                    empty_att_data = r_empty_att.json()
                    self.assertEqual(empty_att_data["sources"], [])
                    self.assertEqual(empty_att_data["auto_attributed_count"], 0)
                    self.assertNotIn("[router_manual.txt", empty_att_data["answer"])
                    self.assertNotIn("[apartment_lease.txt", empty_att_data["answer"])

                    # Empty doc_ids=[] with no attachments returns zero workspace sources cleanly
                    r_empty = client.post(
                        "/api/chat",
                        json={
                            "question": "What is the admin port?",
                            "workspace": "default",
                            "doc_ids": [],
                        },
                    )
                    self.assertEqual(r_empty.status_code, 200, r_empty.text)
                    self.assertEqual(r_empty.json()["sources"], [])

    def test_citefix_rejects_generic_vocabulary_only_overlap(self) -> None:
        answer = (
            "- Healthcare, finance, security, data management\n"
            "- Data mining, search engines, sentiment analysis\n"
        )
        sources = [
            {
                "filename": "USER_GUIDE.md",
                "page": 1,
                "text": "Nullis local data search, security management, and healthcare finance document workspace.",
                "contextual_text": "Nullis local data search, security management, and healthcare finance document workspace.",
            }
        ]
        out_text, meta = attach_missing_citations(answer, sources)
        self.assertEqual(meta["attached_count"], 0)
        self.assertNotIn("USER_GUIDE.md", out_text)


if __name__ == "__main__":
    unittest.main()
