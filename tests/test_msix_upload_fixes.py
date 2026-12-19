"""Regression tests for MSIX file upload, PDF layout fallback, OCR, and packaging fixes."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent import ingestion  # noqa: E402
from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.embeddings import OnnxEmbedder  # noqa: E402
from rag_agent.providers.openai_compat import OpenAICompatibleProvider  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from test_phase9 import FakeEmbedder, FakeProvider, FakeReranker  # noqa: E402


def _make_sample_pdf(path: Path, text: str = "") -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


class MsixUploadFixesTests(unittest.TestCase):
    def test_pdf_extraction_and_uploads_survive_broken_pymupdf_layout_namespace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = _make_sample_pdf(
                root / "field_report.pdf",
                "Station GW-12 measured pH 7.4 and nitrate 3.2 mg/L.",
            )
            pdf_bytes = pdf_path.read_bytes()

            # Simulate the exact MSIX defect: pymupdf.layout exists only as an empty PEP 420 namespace package
            broken_ns = types.ModuleType("pymupdf.layout")
            broken_ns.__path__ = [str(root)]  # type: ignore[attr-defined]
            orig_mod = sys.modules.get("pymupdf.layout")
            orig_get_layout = getattr(pymupdf, "_get_layout", None)
            orig_use_layout = getattr(ingestion.pymupdf4llm, "_use_layout", False)

            try:
                sys.modules["pymupdf.layout"] = broken_ns
                pymupdf._get_layout = None
                ingestion.pymupdf4llm._use_layout = True

                self.assertFalse(ingestion._pymupdf_layout_ready())

                pages = ingestion.extract_pages(pdf_path, enable_ocr=False)
                self.assertEqual(len(pages), 1)
                self.assertIn("GW-12", pages[0][1])

                pages_ocr = ingestion.extract_pages(
                    pdf_path, enable_ocr=True, ocr_engine="rapidocr"
                )
                self.assertEqual(len(pages_ocr), 1)
                self.assertIn("GW-12", pages_ocr[0][1])

                # End-to-end API tests: workspace upload + direct chat attachment parse
                cfg_path = root / "config.json"
                with patch.dict(
                    os.environ,
                    {
                        "RAG_INDEX_DIR": str(root / "index"),
                        "RAG_LOGS_DIR": str(root / "logs"),
                        "RAG_CONFIG_FILE": str(cfg_path),
                        "NULLIS_DISABLE_PRO_PLUGIN": "1",
                    },
                    clear=False,
                ):
                    rt = ServerRuntime(
                        config_path=cfg_path,
                        embedder_factory=FakeEmbedder,
                        reranker_factory=FakeReranker,
                        provider_factory=FakeProvider,
                    )
                    app = create_app(runtime=rt, enable_watcher=False)
                    with TestClient(app) as client:
                        up = client.post(
                            "/api/workspaces/default/upload?ocr=true",
                            files=[("files", ("field_report.pdf", pdf_bytes, "application/pdf"))],
                        )
                        self.assertEqual(up.status_code, 200, up.text)
                        body = up.json()
                        self.assertEqual(body["uploaded_files"], ["field_report.pdf"])
                        self.assertEqual(body["failed_files"], [])
                        self.assertEqual(body["sync"]["indexed"], 1)
                        self.assertGreater(body["sync"]["total_chunks"], 0)

                        att = client.post(
                            "/api/chat/attachments/parse",
                            files=[("files", ("field_report.pdf", pdf_bytes, "application/pdf"))],
                        )
                        self.assertEqual(att.status_code, 200, att.text)
                        atts = att.json()["attachments"]
                        self.assertEqual(len(atts), 1)
                        self.assertIn("GW-12", atts[0]["text"])
            finally:
                if orig_mod is None:
                    sys.modules.pop("pymupdf.layout", None)
                else:
                    sys.modules["pymupdf.layout"] = orig_mod
                pymupdf._get_layout = orig_get_layout
                ingestion.pymupdf4llm._use_layout = orig_use_layout

    def test_rapidocr_fallback_handles_scanned_pdf_and_none_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blank_pdf = _make_sample_pdf(Path(tmp) / "scan.pdf", text="")

            # 1) RapidOCR detects text on scanned page when layout mode is unavailable
            fake_ocr = MagicMock(
                return_value=(
                    [[[[10, 20], [200, 20], [200, 50], [10, 50]], "SCANNED SAMPLE 42", 0.99]],
                    [0.01],
                )
            )
            boxes: dict[int, list[dict[str, object]]] = {}
            with (
                patch.object(ingestion, "_pymupdf_layout_ready", return_value=False),
                patch("rag_agent.pdf_inspector.get_rapidocr_engine", return_value=fake_ocr),
            ):
                pages = ingestion.extract_pages(
                    blank_pdf,
                    enable_ocr=True,
                    ocr_engine="rapidocr",
                    out_boxes=boxes,
                )
            self.assertEqual(len(pages), 1)
            self.assertIn("SCANNED SAMPLE 42", pages[0][1])
            self.assertIn(1, boxes)
            self.assertEqual(boxes[1][0]["source"], "rapidocr")

            # 2) RapidOCR returning None on a blank page must not raise TypeError
            none_ocr = MagicMock(return_value=(None, None))
            with (
                patch.object(ingestion, "_pymupdf_layout_ready", return_value=False),
                patch("rag_agent.pdf_inspector.get_rapidocr_engine", return_value=none_ocr),
            ):
                pages_empty = ingestion.extract_pages(
                    blank_pdf,
                    enable_ocr=True,
                    ocr_engine="rapidocr",
                )
            self.assertEqual(pages_empty, [])

    def test_upload_endpoint_reports_failures_cleans_orphans_and_validates_filenames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config.json"
            with patch.dict(
                os.environ,
                {
                    "RAG_INDEX_DIR": str(root / "index"),
                    "RAG_LOGS_DIR": str(root / "logs"),
                    "RAG_CONFIG_FILE": str(cfg_path),
                    "NULLIS_DISABLE_PRO_PLUGIN": "1",
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=cfg_path,
                    embedder_factory=FakeEmbedder,
                    reranker_factory=FakeReranker,
                    provider_factory=FakeProvider,
                )
                app = create_app(runtime=rt, enable_watcher=False)
                upload_dir = root / "data" / "uploads" / "default"

                with TestClient(app) as client:
                    # 1) Single corrupt PDF returns HTTP 422 and does NOT leave orphan file
                    bad_single = client.post(
                        "/api/workspaces/default/upload",
                        files=[("files", ("corrupt.pdf", b"not-a-pdf", "application/pdf"))],
                    )
                    self.assertEqual(bad_single.status_code, 422)
                    self.assertIn("corrupt.pdf", bad_single.json()["detail"])
                    self.assertFalse((upload_dir / "corrupt.pdf").exists())

                    # 2) Mixed upload succeeds for valid file, reports failed file, and cleans up failed file
                    mixed = client.post(
                        "/api/workspaces/default/upload",
                        files=[
                            ("files", ("good.txt", b"Valid watershed report content.", "text/plain")),
                            ("files", ("broken.pdf", b"not-a-pdf", "application/pdf")),
                        ],
                    )
                    self.assertEqual(mixed.status_code, 200)
                    m_data = mixed.json()
                    self.assertEqual(m_data["uploaded_files"], ["good.txt"])
                    self.assertEqual(len(m_data["failed_files"]), 1)
                    self.assertEqual(m_data["failed_files"][0]["filename"], "broken.pdf")
                    self.assertTrue((upload_dir / "good.txt").exists())
                    self.assertFalse((upload_dir / "broken.pdf").exists())

                    # 3) Windows-illegal filename characters rejected cleanly with 400
                    for bad_name in ("report:2026.txt", "query?.txt", "star*.txt", "trailing. "):
                        bad_fn = client.post(
                            "/api/workspaces/default/upload",
                            files=[("files", (bad_name, b"hello", "text/plain"))],
                        )
                        self.assertEqual(bad_fn.status_code, 400, bad_name)

                    # 4) Duplicate basenames in chat attachments do not collide in temp dir
                    dup_att = client.post(
                        "/api/chat/attachments/parse",
                        files=[
                            ("files", ("note.txt", b"First attachment content", "text/plain")),
                            ("files", ("note.txt", b"Second attachment content", "text/plain")),
                        ],
                    )
                    self.assertEqual(dup_att.status_code, 200)
                    att_texts = [a["text"] for a in dup_att.json()["attachments"]]
                    self.assertIn("First attachment content", att_texts[0])
                    self.assertIn("Second attachment content", att_texts[1])

                    # 5) Embedder connection error returns clean 503 and cleans up newly saved file
                    with patch.object(
                        rt, "sync_workspace", side_effect=ConnectionError("Ollama offline")
                    ):
                        err_up = client.post(
                            "/api/workspaces/default/upload",
                            files=[("files", ("transient.txt", b"will fail embed", "text/plain"))],
                        )
                    self.assertEqual(err_up.status_code, 503)
                    self.assertIn("Ollama offline", err_up.json()["detail"])
                    self.assertFalse((upload_dir / "transient.txt").exists())

    def test_packaged_config_anchors_relative_paths_and_embedder_offline_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_dir = root / "LocalApp"
            cfg_file = root / "config.json"
            cfg_file.write_text(
                json.dumps({"index_dir": "index", "logs_dir": "logs"}),
                encoding="utf-8",
            )
            expected_root = (local_dir / "Nullis") if os.name == "nt" else (local_dir / "nullis")
            with patch.dict(
                os.environ,
                {
                    "NULLIS_PACKAGED": "1",
                    "LOCALAPPDATA": str(local_dir),
                    "XDG_DATA_HOME": str(local_dir),
                    "RAG_INDEX_DIR": "index",
                    "RAG_LOGS_DIR": "logs",
                },
                clear=False,
            ):
                cfg = RagConfig.load(config_path=cfg_file)
                self.assertTrue(cfg.index_dir.is_absolute())
                self.assertEqual(cfg.index_dir, expected_root / "index")
                self.assertEqual(cfg.logs_dir, expected_root / "logs")

        # Magnitude provider must also route Ollama OCR to OllamaProvider
        mag_prov = OpenAICompatibleProvider(
            base_url="http://127.0.0.1:10100/inference/v1",
            provider_name="magnitude",
        )
        with (
            patch.object(ingestion.pymupdf4llm, "to_markdown", return_value=[{"text": ""}]),
            patch.object(ingestion, "_ocr_pdf_with_ollama", return_value=[(1, "ok")]) as mock_ocr,
        ):
            res = ingestion.extract_pages(
                Path("dummy.pdf"),
                enable_ocr=True,
                ocr_engine="ollama",
                provider=mag_prov,
            )
            self.assertEqual(res, [(1, "ok")])
            self.assertEqual(getattr(mock_ocr.call_args.args[2], "name", ""), "ollama")

        # OnnxEmbedder offline fallback uses local_files_only=True on network error
        cfg_emb = RagConfig(embed_provider="onnx", embed_model="nomic-ai/nomic-embed-text-v1.5")
        emb = OnnxEmbedder(cfg_emb)
        calls: list[tuple[str, bool]] = []

        def _fake_hf_download(*, repo_id: str, filename: str, local_files_only: bool = False):
            calls.append((filename, local_files_only))
            if not local_files_only:
                raise OSError("Network unreachable")
            return f"/cached/{filename}"

        fake_tok = MagicMock()
        fake_tok.token_to_id.return_value = 0
        fake_sess = MagicMock()
        fake_sess.get_inputs.return_value = []
        fake_sess.get_outputs.return_value = []

        with (
            patch("rag_agent.embeddings.hf_hub_download", side_effect=_fake_hf_download),
            patch("rag_agent.embeddings.HfApi") as mock_api,
            patch("tokenizers.Tokenizer.from_file", return_value=fake_tok),
            patch("onnxruntime.InferenceSession", return_value=fake_sess),
        ):
            mock_api.return_value.list_repo_files.side_effect = OSError("offline")
            sess, tok = emb._ensure_session()
            self.assertIs(sess, fake_sess)
            self.assertIs(tok, fake_tok)
            self.assertIn(("tokenizer.json", True), calls)

    def test_packaging_spec_entrypoint_desktop_and_frontend_upload_guards(self) -> None:
        spec_src = (ROOT / "packaging" / "windows" / "nullis.spec").read_text(encoding="utf-8")
        self.assertIn("collect_submodules", spec_src)
        self.assertIn('"pymupdf.layout"', spec_src)
        self.assertIn('"pymupdf4llm"', spec_src)
        self.assertIn('"python_multipart"', spec_src)
        self.assertIn('"rag_agent.geo_reference"', spec_src)

        try:
            from PyInstaller.utils.hooks import collect_submodules
        except ImportError:
            collect_submodules = None
        if collect_submodules is not None:
            layout_mods = collect_submodules("pymupdf.layout")
            self.assertIn("pymupdf.layout", layout_mods)
            self.assertIn("pymupdf.layout.DocumentLayoutAnalyzer", layout_mods)

        main_src = (ROOT / "src" / "rag_agent" / "__main__.py").read_text(encoding="utf-8")
        self.assertIn("multiprocessing.freeze_support()", main_src)

        desktop_src = (ROOT / "src" / "rag_agent" / "desktop.py").read_text(encoding="utf-8")
        self.assertIn("os.chdir(writable_root)", desktop_src)

        kb_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "knowledge.js").read_text(encoding="utf-8")
        self.assertIn("const files = Array.from(e.target.files || []);", kb_js)
        self.assertIn("Array.isArray(sync.failed)", kb_js)

        chat_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "chat.js").read_text(encoding="utf-8")
        self.assertIn("const files = Array.from(e.target.files || []);", chat_js)
        self.assertIn("Array.isArray(sync.failed)", chat_js)
        self.assertIn(
            'id="scope-quick-upload" multiple accept=".pdf,.md,.txt,.docx,.pptx,.xlsx,.xlsm,.csv,.tsv,.geojson,.json,.xml,.cdl,.r"',
            chat_js,
        )


if __name__ == "__main__":
    unittest.main()
