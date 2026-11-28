"""Tests for Phase 6: ONNX Reranker, Office formats, Vision PDF, Contextual Summaries."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
from docx import Document
from openpyxl import Workbook
from PIL import Image
from pptx import Presentation

from rag_agent.config import RagConfig
from rag_agent.ingestion import (
    ocr_available,
    parse_and_chunk_file,
    sync_paths,
)
from rag_agent.providers.base import (
    ChatResponse,
    LLMProvider,
    ModelCapabilities,
    ModelInfo,
    StreamChunk,
)
from rag_agent.reranker import HfReranker, resolve_onnx_model
from rag_agent.settings import load_user_settings, set_user_setting
from rag_agent.workspaces import WorkspaceManager
from test_phase1 import FakeEmbedder


class _MockVisionAndContextProvider(LLMProvider):
    name = "mock-vision"

    def __init__(self) -> None:
        self.saw_images = False
        self.prompts: list[str] = []

    def list_models(self, include_capabilities: bool = False) -> list[ModelInfo]:
        del include_capabilities
        return [ModelInfo(name="qwen3.5:4b", provider=self.name)]

    def get_capabilities(self, model: str) -> ModelCapabilities:
        del model
        return ModelCapabilities(tools=True, thinking=True, vision=True)

    def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        tools=None,
        temperature: float = 0.15,
        num_ctx: int = 8192,
        think: bool = False,
    ) -> ChatResponse:
        del model, tools, temperature, num_ctx, think
        last = messages[-1]
        self.prompts.append(str(last.get("content", "")))
        if last.get("images"):
            self.saw_images = True
            return ChatResponse(content="Bar chart showing Q4 throughput reached 9,500 req/s.")
        return ChatResponse(content="This chunk defines platform throughput limits.")

    def stream_chat(self, *args, **kwargs):
        del args, kwargs
        yield StreamChunk(kind="done")


class TestPhase6Features(unittest.TestCase):
    def test_office_formats_and_csv_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. DOCX with heading + table
            docx_path = root / "spec.docx"
            doc = Document()
            doc.add_heading("Storage Engine", level=1)
            doc.add_paragraph("Max shard size is 64 GB.")
            tbl = doc.add_table(rows=2, cols=2)
            tbl.cell(0, 0).text = "Tier"
            tbl.cell(0, 1).text = "Retention"
            tbl.cell(1, 0).text = "Hot"
            tbl.cell(1, 1).text = "30 days"
            doc.save(str(docx_path))

            meta_d, chunks_d = parse_and_chunk_file(docx_path)
            self.assertEqual(meta_d.page_count, 1)
            joined_d = "\n".join(c.contextual_text for c in chunks_d)
            self.assertIn("Storage Engine", joined_d)
            self.assertIn("64 GB", joined_d)
            self.assertIn("| Hot | 30 days |", joined_d)

            # 2. PPTX with slide title, body, notes
            pptx_path = root / "deck.pptx"
            prs = Presentation()
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            slide.shapes.title.text = "Failover Plan"
            slide.placeholders[1].text = "RPO is 30 seconds."
            slide.notes_slide.notes_text_frame.text = "Verify eu-west-1 DNS."
            prs.save(str(pptx_path))

            meta_p, chunks_p = parse_and_chunk_file(pptx_path)
            self.assertEqual(meta_p.page_count, 1)
            joined_p = "\n".join(c.contextual_text for c in chunks_p)
            self.assertIn("Slide 1: Failover Plan", joined_p)
            self.assertIn("RPO is 30 seconds", joined_p)
            self.assertIn("eu-west-1 DNS", joined_p)

            # 3. XLSX with 2 sheets
            xlsx_path = root / "metrics.xlsx"
            wb = Workbook()
            ws1 = wb.active
            ws1.title = "Limits"
            ws1.append(["Parameter", "Value"])
            ws1.append(["Payload", "12 MB"])
            ws2 = wb.create_sheet("Regions")
            ws2.append(["Region", "Role"])
            ws2.append(["eu-central-1", "Primary"])
            wb.save(str(xlsx_path))

            meta_x, chunks_x = parse_and_chunk_file(xlsx_path)
            self.assertEqual(meta_x.page_count, 2)
            joined_x = "\n".join(c.contextual_text for c in chunks_x)
            self.assertIn("Sheet: Limits", joined_x)
            self.assertIn("| Payload | 12 MB |", joined_x)
            self.assertIn("Sheet: Regions", joined_x)

            # 4. CSV
            csv_path = root / "ports.csv"
            csv_path.write_text("Service,Port\nOllama,11434\nLocalRAG,8420\n", encoding="utf-8")
            meta_c, chunks_c = parse_and_chunk_file(csv_path)
            self.assertEqual(meta_c.page_count, 1)
            self.assertIn("| LocalRAG | 8420 |", chunks_c[0].text)

    def test_ocr_available_and_vision_plus_contextual_ingest(self) -> None:
        self.assertTrue(ocr_available())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "chart.png"
            Image.new("RGB", (120, 80), color=(20, 120, 200)).save(str(img_path))

            pdf_path = root / "visual_report.pdf"
            pdf = pymupdf.open()
            page = pdf.new_page()
            page.insert_text((50, 60), "Q4 Throughput Chart", fontsize=14)
            page.insert_image(pymupdf.Rect(50, 80, 250, 200), filename=str(img_path))
            pdf.save(str(pdf_path))
            pdf.close()

            provider = _MockVisionAndContextProvider()
            cfg = RagConfig(
                index_dir=root / "index",
                logs_dir=root / "logs",
                enable_vision_parsing=True,
                enable_contextual_summaries=True,
            )
            store = WorkspaceManager(cfg.index_dir).open_store("default")
            try:
                res = sync_paths(
                    [pdf_path], store, FakeEmbedder(dim=4), cfg, provider=provider
                )
                self.assertEqual(res.indexed, 1)
                self.assertTrue(provider.saw_images)

                chunks = store._load_all_chunks()
                self.assertGreaterEqual(len(chunks), 1)
                ctx_text = "\n".join(c["contextual_text"] for c in chunks)
                self.assertIn("9,500 req/s", ctx_text)
                self.assertIn("[Context: This chunk defines platform throughput limits.]", ctx_text)
            finally:
                store.close()

    def test_onnx_reranker_presets_and_batched_scoring(self) -> None:
        repo, onnx_file = resolve_onnx_model("BAAI/bge-reranker-v2-m3")
        self.assertEqual(repo, "onnx-community/bge-reranker-v2-m3-ONNX")
        self.assertEqual(onnx_file, "onnx/model_int8.onnx")

        repo2, onnx_file2 = resolve_onnx_model("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.assertEqual(repo2, "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.assertEqual(onnx_file2, "onnx/model_quint8_avx2.onnx")

        reranker = HfReranker(RagConfig())
        candidates = [
            {"doc_id": "1", "chunk_index": 0, "contextual_text": "Irrelevant text"},
            {"doc_id": "1", "chunk_index": 1, "contextual_text": "Exact match text"},
        ]
        with patch.object(
            reranker, "_score_pairs", return_value=np.array([-3.0, 4.0], dtype=np.float64)
        ):
            ranked = reranker.rerank("Exact match", candidates, top_k=2)

        self.assertEqual(ranked[0]["chunk_index"], 1)
        self.assertGreater(ranked[0]["rerank_score"], 0.95)
        self.assertLess(ranked[1]["rerank_score"], 0.1)

    def test_new_phase6_settings_persist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "config.json"
            set_user_setting("enable_vision_parsing", "true", path=cfg_file)
            set_user_setting("enable_contextual_summaries", "true", path=cfg_file)
            loaded = load_user_settings(cfg_file)
            self.assertIs(loaded["enable_vision_parsing"], True)
            self.assertIs(loaded["enable_contextual_summaries"], True)


if __name__ == "__main__":
    unittest.main()
