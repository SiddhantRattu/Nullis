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
from rag_agent.embeddings import (
    ONNX_EMBED_PRESETS,
    OllamaEmbedder,
    OnnxEmbedder,
    create_embedder,
    pool_hidden_states,
    resolve_onnx_embed_spec,
)
from rag_agent.ingestion import (
    OCR_PRESETS,
    doctags_to_markdown,
    ocr_available,
    parse_and_chunk_file,
    resolve_ocr_preset,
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
            self.assertIn("Dataset Summary: 2 columns, 2 data rows.", chunks_c[0].text)
            self.assertIn("1. Service | 2. Port", chunks_c[0].text)
            self.assertIn("| LocalRAG | 8420 |", chunks_c[0].text)

    def test_wide_csv_schema_summary_and_row_aligned_table_chunking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "wide_29cols.csv"
            headers = [f"col_{i:02d}" for i in range(1, 30)]
            lines = [",".join(headers)]
            for r in range(1, 26):
                lines.append(",".join(f"r{r}_v{c}" for c in range(1, 30)))
            csv_path.write_text("\n".join(lines), encoding="utf-8")

            meta, chunks = parse_and_chunk_file(
                csv_path,
                chunk_size_chars=1200,
                chunk_overlap_chars=200,
            )
            self.assertEqual(meta.page_count, 1)
            self.assertGreater(len(chunks), 2)

            combined = "\n".join(c.text for c in chunks)
            self.assertIn("Dataset Summary: 29 columns, 25 data rows.", combined)
            self.assertIn("Columns (29 total):", combined)
            self.assertIn("1. col_01", combined)
            self.assertIn("29. col_29", combined)

            expected_header = "| " + " | ".join(headers) + " |"
            for chunk in chunks:
                pipe_lines = [l.strip() for l in chunk.text.splitlines() if l.strip().startswith("|")]
                if not pipe_lines:
                    continue
                self.assertEqual(pipe_lines[0], expected_header)
                for pl in pipe_lines:
                    self.assertTrue(pl.endswith("|"))
                    self.assertEqual(len(pl.strip("| ").split("|")), 29)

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
            set_user_setting("embed_provider", "onnx", path=cfg_file)
            set_user_setting("embed_device", "cpu", path=cfg_file)
            loaded = load_user_settings(cfg_file)
            self.assertIs(loaded["enable_vision_parsing"], True)
            self.assertIs(loaded["enable_contextual_summaries"], True)
            self.assertEqual(loaded["embed_provider"], "onnx")
            self.assertEqual(loaded["embed_device"], "cpu")

    def test_onnx_embedder_presets_pooling_routing_and_settings(self) -> None:
        for preset in (
            "nomic-ai/nomic-embed-text-v1.5",
            "onnx-community/embeddinggemma-300m-ONNX",
            "onnx-community/Qwen3-Embedding-0.6B-ONNX",
            "Xenova/bge-base-en-v1.5",
        ):
            self.assertIn(preset, ONNX_EMBED_PRESETS)
            spec = resolve_onnx_embed_spec(preset)
            self.assertEqual(spec["repo"], preset)
            self.assertTrue(spec["onnx_file"].endswith(".onnx"))

        # Pooling correctness across mean / cls / last_token / sentence_embedding
        hidden = np.array(
            [
                [[1.0, 0.0], [3.0, 0.0], [99.0, 99.0]],
                [[2.0, 4.0], [4.0, 8.0], [6.0, 12.0]],
            ],
            dtype=np.float32,
        )
        mask = np.array([[1, 1, 0], [1, 1, 1]], dtype=np.int64)
        mean_p = pool_hidden_states({"last_hidden_state": hidden}, mask, "mean")
        np.testing.assert_allclose(mean_p, [[2.0, 0.0], [4.0, 8.0]], atol=1e-5)

        cls_p = pool_hidden_states({"last_hidden_state": hidden}, mask, "cls")
        np.testing.assert_allclose(cls_p, [[1.0, 0.0], [2.0, 4.0]], atol=1e-5)

        last_p = pool_hidden_states({"last_hidden_state": hidden}, mask, "last_token")
        np.testing.assert_allclose(last_p, [[3.0, 0.0], [6.0, 12.0]], atol=1e-5)

        sent_p = pool_hidden_states(
            {"sentence_embedding": np.array([[5.0, 6.0]], dtype=np.float32)},
            np.array([[1]], dtype=np.int64),
            "sentence_embedding",
        )
        np.testing.assert_allclose(sent_p, [[5.0, 6.0]], atol=1e-5)

        # Routing + normalized mocked embeddings
        cfg_onnx = RagConfig(
            embed_provider="onnx",
            embed_model="nomic-ai/nomic-embed-text-v1.5",
            embed_device="cpu",
        )
        emb = create_embedder(cfg_onnx)
        self.assertIsInstance(emb, OnnxEmbedder)

        def _fake_run(batch: list[str]) -> np.ndarray:
            arr = np.array([[3.0, 4.0] for _ in batch], dtype=np.float32)
            norms = np.linalg.norm(arr, axis=-1, keepdims=True)
            return arr / norms

        with patch.object(emb, "_run_model", side_effect=_fake_run) as mocked:
            vecs = emb.embed_documents(["doc one", "doc two"])
            qvec = emb.embed_query("query one")
            self.assertTrue(mocked.call_args_list[0].args[0][0].startswith("search_document: "))
            self.assertTrue(mocked.call_args_list[1].args[0][0].startswith("search_query: "))

        self.assertEqual(vecs.shape, (2, 2))
        self.assertAlmostEqual(float(np.linalg.norm(vecs[0])), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(qvec)), 1.0, places=5)

        cfg_ollama = RagConfig(embed_provider="ollama", embed_model="nomic-embed-text:latest")
        self.assertIsInstance(create_embedder(cfg_ollama), OllamaEmbedder)

    def test_nextgen_ollama_ocr_presets_doctags_and_glm_ocr(self) -> None:
        self.assertIn("rapidocr", OCR_PRESETS)
        self.assertIn("ibm/granite-docling:258m", OCR_PRESETS)
        self.assertIn("glm-ocr", OCR_PRESETS)
        self.assertEqual(resolve_ocr_preset("rapidocr", "")["engine"], "rapidocr")
        self.assertEqual(
            resolve_ocr_preset("ollama", "ibm/granite-docling:258m")["postprocess"],
            "doctags",
        )
        self.assertEqual(
            resolve_ocr_preset("ollama", "glm-ocr")["postprocess"],
            "markdown",
        )

        # DocTags XML/OTSL -> clean Markdown header, table & bullet conversion
        raw_doctag = (
            "<doctag><section_header_level_1><loc_10>SLA Limits</section_header_level_1>"
            "<otsl><ched>Metric<ched>Limit<nl><fcel>Max Payload<fcel>128 MB<nl>"
            "<fcel>Retry<ecel><nl></otsl>"
            "<list_item>Enforced on all regions</list_item></doctag>"
        )
        md = doctags_to_markdown(raw_doctag)
        self.assertIn("# SLA Limits", md)
        self.assertIn("| Metric | Limit |", md)
        self.assertIn("| Max Payload | 128 MB |", md)
        self.assertIn("- Enforced on all regions", md)

        class _MockOcrProvider(LLMProvider):
            name = "mock-ocr"

            def __init__(self) -> None:
                self.calls: list[tuple[str, str, int]] = []

            def list_models(self, include_capabilities: bool = False) -> list[ModelInfo]:
                del include_capabilities
                return []

            def get_capabilities(self, model: str) -> ModelCapabilities:
                del model
                return ModelCapabilities(vision=True)

            def chat(self, model, messages, *, tools=None, temperature=0.0, num_ctx=4096, think=False):
                del tools, temperature, num_ctx, think
                msg = messages[-1]
                self.calls.append((model, str(msg.get("content", "")), len(msg.get("images") or [])))
                if "granite-docling" in model:
                    return ChatResponse(content=raw_doctag)
                return ChatResponse(content="# Invoice #INV-902\n\n| Field | Value |\n| --- | --- |\n| Total | $4,250.00 |\n")

            def stream_chat(self, *args, **kwargs):
                del args, kwargs
                yield StreamChunk(kind="done")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            set_user_setting("ocr_engine", "ollama", path=cfg_file)
            set_user_setting("ocr_model", "glm-ocr", path=cfg_file)
            loaded = load_user_settings(cfg_file)
            self.assertEqual(loaded["ocr_engine"], "ollama")
            self.assertEqual(loaded["ocr_model"], "glm-ocr")

            pdf_path = root / "scanned_invoice.pdf"
            doc = pymupdf.open()
            page = doc.new_page()
            img_path = root / "scan.png"
            Image.new("RGB", (100, 60), color=(240, 240, 240)).save(str(img_path))
            page.insert_image(pymupdf.Rect(10, 10, 150, 90), filename=str(img_path))
            doc.save(str(pdf_path))
            doc.close()

            prov = _MockOcrProvider()
            cfg_docling = RagConfig(
                index_dir=root / "idx1",
                logs_dir=root / "logs1",
                enable_ocr=True,
                ocr_engine="ollama",
                ocr_model="ibm/granite-docling:258m",
            )
            store1 = WorkspaceManager(cfg_docling.index_dir).open_store("default")
            try:
                res1 = sync_paths([pdf_path], store1, FakeEmbedder(dim=4), cfg_docling, provider=prov)
                self.assertEqual(res1.indexed, 1)
                self.assertEqual(prov.calls[0][0], "ibm/granite-docling:258m")
                self.assertEqual(prov.calls[0][1], "Convert this page to docling.")
                self.assertEqual(prov.calls[0][2], 1)
                txt1 = "\n".join(c["text"] for c in store1._load_all_chunks())
                self.assertIn("| Max Payload | 128 MB |", txt1)
            finally:
                store1.close()

            cfg_glm = RagConfig(
                index_dir=root / "idx2",
                logs_dir=root / "logs2",
                enable_ocr=True,
                ocr_engine="ollama",
                ocr_model="glm-ocr",
            )
            store2 = WorkspaceManager(cfg_glm.index_dir).open_store("default")
            try:
                res2 = sync_paths([pdf_path], store2, FakeEmbedder(dim=4), cfg_glm, provider=prov)
                self.assertEqual(res2.indexed, 1)
                self.assertEqual(prov.calls[1][0], "glm-ocr")
                txt2 = "\n".join(c["text"] for c in store2._load_all_chunks())
                self.assertIn("INV-902", txt2)
                self.assertIn("4,250.00", txt2)
            finally:
                store2.close()

    def test_duckdb_readonly_query_table_csv_xlsx_and_security(self) -> None:
        import json
        import sqlite3
        from rag_agent.agent import RagAgent
        from rag_agent.duckdb_tool import validate_readonly_sql

        class _DummyProvider:
            def chat(self, messages, tools=None, think=False):
                raise NotImplementedError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "sales.csv"
            csv_path.write_text(
                "region,amount,units\nNorth,100.5,2\nSouth,200.0,3\nNorth,50.5,1\n",
                encoding="utf-8",
            )
            xlsx_path = root / "budget.xlsx"
            wb = Workbook()
            ws = wb.active
            ws.title = "Summary"
            ws.append(["department", "cap"])
            ws.append(["Engineering", 5000])
            ws.append(["Sales", 3000])
            wb.save(xlsx_path)

            outside_secret = root / "secret.csv"
            outside_secret.write_text("secret_code\nTOPSECRET\n", encoding="utf-8")

            cfg = RagConfig(index_dir=root / "idx", logs_dir=root / "logs")
            store = WorkspaceManager(cfg.index_dir).open_store("default")
            try:
                embedder = FakeEmbedder(dim=4)
                res = sync_paths([csv_path, xlsx_path], store, embedder, cfg)
                self.assertEqual(res.indexed, 2)

                agent = RagAgent(cfg, provider=_DummyProvider(), store=store, embedder=embedder, reranker=None)
                active_names = [t["function"]["name"] for t in agent._active_tools()]
                self.assertIn("query_table", active_names)

                docs_out, _ = agent._execute_tool("list_documents", {}, [], set())
                docs_parsed = json.loads(docs_out)
                all_tbls = [
                    t["table_name"]
                    for d in docs_parsed
                    for t in d.get("duckdb_tables", [])
                ]
                self.assertIn("sales", all_tbls)
                self.assertIn("budget", all_tbls)

                agg_out, _ = agent._execute_tool(
                    "query_table",
                    {
                        "sql": (
                            "WITH s AS (SELECT region, amount FROM sales) "
                            "SELECT region, SUM(amount) AS total_amt, COUNT(*) AS n "
                            "FROM s GROUP BY region ORDER BY region"
                        )
                    },
                    [],
                    set(),
                )
                agg_data = json.loads(agg_out)
                self.assertNotIn("error", agg_data)
                self.assertEqual(agg_data["row_count"], 2)
                self.assertEqual(agg_data["rows"][0]["region"], "North")
                self.assertAlmostEqual(float(agg_data["rows"][0]["total_amt"]), 151.0, places=3)
                self.assertEqual(agg_data["rows"][1]["region"], "South")
                self.assertAlmostEqual(float(agg_data["rows"][1]["total_amt"]), 200.0, places=3)

                xlsx_out, _ = agent._execute_tool(
                    "query_table",
                    {"sql": "SELECT SUM(cap) AS total_cap FROM budget"},
                    [],
                    set(),
                )
                xlsx_data = json.loads(xlsx_out)
                self.assertEqual(int(xlsx_data["rows"][0]["total_cap"]), 8000)

                cap_out, _ = agent._execute_tool(
                    "query_table",
                    {"sql": "SELECT * FROM sales ORDER BY amount", "max_rows": 2},
                    [],
                    set(),
                )
                cap_data = json.loads(cap_out)
                self.assertEqual(cap_data["row_count"], 2)
                self.assertTrue(cap_data["truncated"])

                for bad_sql in (
                    "DROP TABLE sales",
                    "DELETE FROM sales",
                    "SELECT 1; DROP TABLE sales",
                    f"SELECT * FROM read_csv_auto('{outside_secret.as_posix()}')",
                    "ATTACH 'x.db' AS x",
                    "PRAGMA version",
                ):
                    with self.assertRaises(ValueError):
                        validate_readonly_sql(bad_sql)
                    bad_out, _ = agent._execute_tool("query_table", {"sql": bad_sql}, [], set())
                    self.assertIn("error", json.loads(bad_out))
            finally:
                store.close()

    def test_sqlite_vec_single_file_storage_upsert_delete_and_migration(self) -> None:
        import sqlite3
        from rag_agent.store import ChunkRecord, DocumentMeta

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_mgr = WorkspaceManager(root / "idx")
            store = ws_mgr.open_store("default")
            try:
                self.assertEqual(store.vector_backend, "sqlite-vec")

                store.upsert_document(
                    DocumentMeta(
                        doc_id="d1",
                        filename="alpha.txt",
                        path=str(root / "alpha.txt"),
                        sha256="sha1",
                        page_count=1,
                        chunk_count=1,
                        indexed_at="2026-01-01T00:00:00Z",
                    ),
                    [
                        ChunkRecord(
                            doc_id="d1",
                            filename="alpha.txt",
                            page=1,
                            section="intro",
                            chunk_index=0,
                            text="alpha content",
                            contextual_text="alpha content",
                        )
                    ],
                    np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                )
                store.upsert_document(
                    DocumentMeta(
                        doc_id="d2",
                        filename="beta.txt",
                        path=str(root / "beta.txt"),
                        sha256="sha2",
                        page_count=1,
                        chunk_count=1,
                        indexed_at="2026-01-01T00:00:00Z",
                    ),
                    [
                        ChunkRecord(
                            doc_id="d2",
                            filename="beta.txt",
                            page=1,
                            section="intro",
                            chunk_index=0,
                            text="beta content",
                            contextual_text="beta content",
                        )
                    ],
                    np.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
                )

                self.assertFalse(store.emb_path.exists())
                self.assertTrue(store._has_vec_table())

                hits = store.dense_search(np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32), top_k=2)
                self.assertEqual(len(hits), 2)
                self.assertEqual(hits[0]["doc_id"], "d2")
                self.assertAlmostEqual(hits[0]["dense_score"], 1.0, places=4)

                deleted = store.delete_documents(["d1"])
                self.assertEqual(deleted, 1)
                self.assertFalse(store.emb_path.exists())
                hits_after_del = store.dense_search(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=2)
                self.assertEqual([h["doc_id"] for h in hits_after_del], ["d2"])

                # Update existing d2 vector in place via upsert_document
                store.upsert_document(
                    DocumentMeta(
                        doc_id="d2",
                        filename="beta.txt",
                        path=str(root / "beta.txt"),
                        sha256="sha2b",
                        page_count=1,
                        chunk_count=1,
                        indexed_at="2026-01-02T00:00:00Z",
                    ),
                    [
                        ChunkRecord(
                            doc_id="d2",
                            filename="beta.txt",
                            page=1,
                            section="intro",
                            chunk_index=0,
                            text="beta updated",
                            contextual_text="beta updated",
                        )
                    ],
                    np.asarray([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32),
                )
                hits_upd = store.dense_search(np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.float32), top_k=2)
                self.assertEqual(len(hits_upd), 1)
                self.assertAlmostEqual(hits_upd[0]["dense_score"], 1.0, places=4)
                self.assertEqual(hits_upd[0]["text"], "beta updated")
            finally:
                store.close()

            # Verify transparent migration from legacy embeddings.npy into store.db vec_chunks
            legacy_dir = root / "idx" / "legacy"
            legacy_dir.mkdir(parents=True, exist_ok=True)
            legacy_db = legacy_dir / "store.db"
            legacy_emb = legacy_dir / "embeddings.npy"
            conn = sqlite3.connect(str(legacy_db))
            conn.executescript(
                """
                CREATE TABLE collection_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE documents (
                    doc_id TEXT PRIMARY KEY, filename TEXT NOT NULL, path TEXT NOT NULL,
                    sha256 TEXT NOT NULL, page_count INTEGER NOT NULL, chunk_count INTEGER NOT NULL,
                    indexed_at TEXT NOT NULL
                );
                CREATE TABLE chunks (
                    row_idx INTEGER PRIMARY KEY, doc_id TEXT NOT NULL, filename TEXT NOT NULL,
                    page INTEGER NOT NULL, section TEXT NOT NULL, chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL, contextual_text TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT INTO documents VALUES ('leg1', 'l1.txt', 'l1.txt', 's1', 1, 2, '2026-01-01')"
            )
            conn.execute(
                "INSERT INTO chunks VALUES (0, 'leg1', 'l1.txt', 1, 's', 0, 'first', 'first')"
            )
            conn.execute(
                "INSERT INTO chunks VALUES (1, 'leg1', 'l1.txt', 1, 's', 1, 'second', 'second')"
            )
            conn.commit()
            conn.close()
            np.save(legacy_emb, np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32))

            migrated_store = ws_mgr.open_store("legacy")
            try:
                hits_leg = migrated_store.dense_search(np.asarray([0.0, 1.0, 0.0], dtype=np.float32), top_k=2)
                self.assertEqual(hits_leg[0]["text"], "second")
                self.assertAlmostEqual(hits_leg[0]["dense_score"], 1.0, places=4)
                self.assertTrue(migrated_store._has_vec_table())
                self.assertFalse(legacy_emb.exists())
            finally:
                migrated_store.close()

    def test_fts5_and_sqlite_vec_int8_storage_and_exact_codes(self) -> None:
        from rag_agent.store import ChunkRecord, DocumentMeta

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_mgr = WorkspaceManager(root / "idx")
            store = ws_mgr.open_store("fts_int8")
            try:
                self.assertEqual(store.vector_backend, "sqlite-vec")
                self.assertEqual(store.lexical_backend, "fts5")
                store.upsert_document(
                    DocumentMeta(
                        doc_id="docA",
                        filename="runbook.md",
                        path=str(root / "runbook.md"),
                        sha256="sA",
                        page_count=1,
                        chunk_count=2,
                        indexed_at="2026-01-01T00:00:00Z",
                    ),
                    [
                        ChunkRecord(
                            doc_id="docA",
                            filename="runbook.md",
                            page=1,
                            section="errors",
                            chunk_index=0,
                            text="Handle ERR-ING-429 with exponential backoff.",
                            contextual_text="[Document: runbook.md | Page: 1]\nHandle ERR-ING-429 with exponential backoff.",
                        ),
                        ChunkRecord(
                            doc_id="docA",
                            filename="runbook.md",
                            page=2,
                            section="limits",
                            chunk_index=1,
                            text="General rate limit policies apply across tenants.",
                            contextual_text="[Document: runbook.md | Page: 2]\nGeneral rate limit policies apply across tenants.",
                        ),
                    ],
                    np.asarray(
                        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32
                    ),
                )
                self.assertEqual(store._vec_storage_mode(), "int8")
                nbytes = store.conn.execute(
                    "SELECT length(embedding) FROM vec_chunks LIMIT 1"
                ).fetchone()[0]
                self.assertEqual(nbytes, 4)  # 4 dims * 1 byte/dim (int8)

                fts_hits = store.bm25_search("ERR-ING-429", top_k=2)
                self.assertEqual(len(fts_hits), 1)
                self.assertEqual(fts_hits[0]["chunk_index"], 0)

                dense_hits = store.dense_search(
                    np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32), top_k=2
                )
                self.assertEqual(dense_hits[0]["chunk_index"], 1)

                # Deleting document removes FTS5 rows cleanly too
                self.assertEqual(store.delete_documents(["docA"]), 1)
                self.assertEqual(store.bm25_search("ERR-ING-429", top_k=2), [])
            finally:
                store.close()

    def test_ettin_reranker_presets_and_dynamic_padding(self) -> None:
        from unittest.mock import MagicMock
        import numpy as np
        from rag_agent.reranker import HfReranker, _resolve_reranker_max_length, resolved_repo_id

        repo17, file17 = resolve_onnx_model("cross-encoder/ettin-reranker-17m-v1")
        self.assertEqual(repo17, "bpmatt/ettin-reranker-17m-onnx")
        self.assertEqual(file17, "onnx/model.onnx")

        repo_jina, file_jina = resolve_onnx_model("jinaai/jina-reranker-v1-turbo-en")
        self.assertEqual(repo_jina, "jinaai/jina-reranker-v1-turbo-en")
        self.assertEqual(file_jina, "onnx/model_int8.onnx")

        repo_mx, file_mx = resolve_onnx_model("mixedbread-ai/mxbai-rerank-xsmall-v1")
        self.assertEqual(repo_mx, "mixedbread-ai/mxbai-rerank-xsmall-v1")
        self.assertEqual(file_mx, "onnx/model_quantized.onnx")

        self.assertEqual(resolved_repo_id("cross-encoder/ettin-reranker-17m-v1"), "bpmatt/ettin-reranker-17m-onnx")
        self.assertEqual(_resolve_reranker_max_length("cross-encoder/ettin-reranker-17m-v1"), 2048)
        self.assertEqual(_resolve_reranker_max_length("jinaai/jina-reranker-v1-turbo-en"), 1024)
        self.assertEqual(_resolve_reranker_max_length("cross-encoder/ms-marco-MiniLM-L-6-v2"), 512)

        # Non-classifier ONNX exports (3D last_hidden_state) must raise rather than mis-rank
        reranker = HfReranker(RagConfig(reranker_model="broken/backbone-only"))
        fake_tok = MagicMock()
        fake_enc = MagicMock(ids=[1, 2, 3], attention_mask=[1, 1, 1], type_ids=[0, 0, 0])
        fake_tok.encode_batch.return_value = [fake_enc, fake_enc]
        fake_sess = MagicMock()
        fake_sess.run.return_value = [np.zeros((2, 8, 384), dtype=np.float32)]
        reranker._session = fake_sess
        reranker._tokenizer = fake_tok
        reranker._input_names = {"input_ids", "attention_mask"}
        with self.assertRaises(RuntimeError):
            reranker._score_pairs([("q", "a"), ("q", "b")])


if __name__ == "__main__":
    unittest.main()
