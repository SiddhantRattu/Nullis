"""Phase 14 tests: Nullis v0.2.2 Phase 2 (Visual BBoxes, Calibrated Trust, Neural Span Audit, White-Box Extract)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.citefix import (  # noqa: E402
    NeuralSpanVerifier,
    _extract_flagged_spans_from_probs,
    calibrate_trust_score,
)
from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.extractor import batch_extract  # noqa: E402
from rag_agent.ingestion import ChunkRecord, DocumentMeta, extract_doctags_boxes, parse_and_chunk_file  # noqa: E402
from rag_agent.pdf_inspector import render_pdf_page_with_highlights  # noqa: E402
from rag_agent.providers.base import ChatResponse  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from test_phase9 import FakeEmbedder, FakeProvider, FakeReranker  # noqa: E402


class Phase2V022Tests(unittest.TestCase):
    def test_doctags_bbox_extraction_and_store_pdf_inspector_fallback(self) -> None:
        raw_doctag = (
            "<doctag><section_header_level_1><loc_0><loc_50><loc_250><loc_125>"
            "Consolidated Revenue Highlights</section_header_level_1>"
            "<text><loc_10><loc_150><loc_400><loc_220>FY2025 revenue was $4,820 million.</text></doctag>"
        )
        dt_boxes = extract_doctags_boxes(raw_doctag)
        self.assertEqual(len(dt_boxes), 2)
        self.assertAlmostEqual(dt_boxes[0]["x0"], 0.0)
        self.assertAlmostEqual(dt_boxes[0]["y0"], 0.1)
        self.assertAlmostEqual(dt_boxes[0]["x1"], 0.5)
        self.assertAlmostEqual(dt_boxes[0]["y1"], 0.25)
        self.assertEqual(dt_boxes[0]["source"], "doctags")
        self.assertIn("Consolidated Revenue Highlights", dt_boxes[0]["text"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create a PDF with one born-digital page and one image-only blank-text page
            born_pdf = root / "born.pdf"
            doc = pymupdf.open()
            p1 = doc.new_page(width=600, height=800)
            p1.insert_text((72, 100), "Annual revenue grew to $4,820 million in FY2025.")
            doc.save(str(born_pdf))
            doc.close()

            meta, chunks = parse_and_chunk_file(born_pdf)
            self.assertEqual(meta.page_count, 1)
            self.assertTrue(len(chunks) >= 1)
            self.assertTrue(chunks[0].bbox_json)

            blank_pdf = root / "scanned_stub.pdf"
            sdoc = pymupdf.open()
            sdoc.new_page(width=500, height=700)  # zero embedded text layer
            sdoc.save(str(blank_pdf))
            sdoc.close()

            store = HybridStore(root / "index")
            try:
                scanned_chunk = ChunkRecord(
                    doc_id="scan1",
                    filename="scanned_stub.pdf",
                    page=1,
                    section="Overview",
                    chunk_index=0,
                    text="FY2025 revenue reached $4,820 million.",
                    contextual_text="FY2025 revenue reached $4,820 million.",
                    bbox_json=json.dumps(dt_boxes),
                )
                s_meta = DocumentMeta(
                    doc_id="scan1",
                    filename="scanned_stub.pdf",
                    path=str(blank_pdf),
                    sha256="scan",
                    page_count=1,
                    chunk_count=1,
                    indexed_at="2026-12-05T00:00:00Z",
                )
                store.upsert_document(s_meta, [scanned_chunk], np.ones((1, 8), dtype=np.float32))
                page_boxes = store.get_page_boxes("scan1", 1)
                self.assertEqual(len(page_boxes), 2)

                png, rendered_boxes = render_pdf_page_with_highlights(
                    blank_pdf,
                    1,
                    excerpt="revenue $4,820 million",
                    fallback_boxes=page_boxes,
                )
                self.assertTrue(png.startswith(b"\x89PNG"))
                self.assertEqual(len(rendered_boxes), 2)
                self.assertEqual({b["x0"] for b in rendered_boxes}, {0.0, 10.0})
            finally:
                store.close()

    def test_calibrate_trust_score_three_states_and_neural_span_helper(self) -> None:
        # 1) Verified green ("ship")
        hi = calibrate_trust_score(
            [{"filename": "a.md", "rerank_score": 0.91}, {"filename": "b.md", "rerank_score": 0.42}],
            {"total_citations": 2, "supported_count": 2, "unsupported_count": 0, "support_rate": 1.0},
            logprobs=[{"logprob": -0.05}, {"logprob": -0.08}],
            min_rerank_score=0.25,
        )
        self.assertEqual(hi["tier"], "verified")
        self.assertEqual(hi["recommended_action"], "ship")
        self.assertGreater(hi["score"], 0.7)

        # 2) Verify amber ("escalate") when unsupported citation or moderate score
        med = calibrate_trust_score(
            [{"filename": "a.md", "rerank_score": 0.52}, {"filename": "b.md", "rerank_score": 0.48}],
            {"total_citations": 2, "supported_count": 1, "unsupported_count": 1, "support_rate": 0.5},
            min_rerank_score=0.25,
        )
        self.assertEqual(med["tier"], "verify")
        self.assertEqual(med["recommended_action"], "escalate")

        # 3) Abstain red when below min_rerank_score
        lo = calibrate_trust_score(
            [{"filename": "a.md", "rerank_score": 0.12}],
            {"total_citations": 1, "supported_count": 0, "unsupported_count": 1, "support_rate": 0.0},
            min_rerank_score=0.25,
        )
        self.assertEqual(lo["tier"], "abstain")
        self.assertEqual(lo["recommended_action"], "abstain")

        # Span extraction groups consecutive high-prob answer tokens
        ans = "Revenue was $900M in Paris."
        prefix_len = 10
        offsets = [
            (0, 9),
            (10, 17),   # Revenue
            (18, 21),   # was
            (22, 27),   # $900M
            (28, 30),   # in
            (31, 37),   # Paris.
        ]
        probs = [0.99, 0.1, 0.1, 0.88, 0.2, 0.91]
        spans = _extract_flagged_spans_from_probs(
            offsets, probs, ans, answer_start_char=prefix_len, threshold=0.5
        )
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0]["text"], "$900M")
        self.assertEqual(spans[1]["text"], "Paris.")

    def test_chat_and_verify_spans_endpoints(self) -> None:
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
                    # Graceful offline response when LettuceDetect model is not cached
                    with patch.object(
                        NeuralSpanVerifier,
                        "_ensure_session",
                        side_effect=FileNotFoundError("not cached"),
                    ):
                        vs = client.post(
                            "/api/verify-spans",
                            json={
                                "answer": "Revenue was $500M.",
                                "sources": [{"text": "Revenue was $400M."}],
                                "allow_download": False,
                            },
                        )
                        self.assertEqual(vs.status_code, 200)
                        self.assertFalse(vs.json()["enabled"])
                        self.assertEqual(vs.json()["unsupported_count"], 0)

                    # Ingest doc and verify /api/chat returns trust_calibration
                    sample_md = root / "report.md"
                    sample_md.write_text("# Earnings\n\nRevenue reached $4,820 million.", encoding="utf-8")
                    up = client.post(
                        "/api/workspaces/default/upload",
                        files={"files": ("report.md", sample_md.read_bytes(), "text/markdown")},
                    )
                    self.assertEqual(up.status_code, 200)
                    chat_res = client.post(
                        "/api/chat",
                        json={"question": "What was revenue?", "rag_mode": "direct"},
                    )
                    self.assertEqual(chat_res.status_code, 200)
                    body = chat_res.json()
                    self.assertIn("trust_calibration", body)
                    self.assertIn(body["trust_calibration"]["tier"], {"verified", "verify", "abstain"})

                    # Confirm UI chat.js renders trust_calibration badge
                    ui_chat = client.get("/static/views/chat.js")
                    self.assertEqual(ui_chat.status_code, 200)
                    self.assertIn("trust_calibration", ui_chat.text)

    def test_extractor_reasoning_first_schema_and_whitebox_flags(self) -> None:
        captured: list[dict] = []

        class _WhiteBoxMockProvider:
            name = "huggingface"

            def chat(
                self,
                model,
                messages,
                *,
                tools=None,
                temperature=0.05,
                num_ctx=8192,
                think=False,
                cache_prompt=None,
                response_format=None,
                spec_type=None,
            ):
                captured.append(
                    {
                        "cache_prompt": cache_prompt,
                        "response_format": response_format,
                        "spec_type": spec_type,
                    }
                )
                return ChatResponse(
                    content=json.dumps(
                        {
                            "_rationale": "Explicitly stated on page 1.",
                            "Vendor": "Acme Corp",
                            "_pages": [1],
                        }
                    )
                )

        with tempfile.TemporaryDirectory() as tmp:
            store = HybridStore(Path(tmp) / "index")
            try:
                m = DocumentMeta("d1", "inv.pdf", "inv.pdf", "h1", 1, 1, "2026-12-05T00:00:00Z")
                c = ChunkRecord("d1", "inv.pdf", 1, "Summary", 0, "Vendor: Acme Corp", "Vendor: Acme Corp")
                store.upsert_document(m, [c], np.ones((1, 8), dtype=np.float32))
                res = batch_extract(
                    store,
                    FakeEmbedder(),
                    FakeReranker(),
                    _WhiteBoxMockProvider(),
                    RagConfig(),
                    fields=["Vendor"],
                )
                self.assertEqual(res["rows"][0]["Vendor"], "Acme Corp")
                self.assertEqual(captured[0]["cache_prompt"], True)
                self.assertEqual(captured[0]["spec_type"], "ngram-mod")
                props = list(captured[0]["response_format"]["json_schema"]["schema"]["properties"].keys())
                self.assertEqual(props[0], "_rationale")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
