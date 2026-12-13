"""Tests for Phase 7: Saved chats, exports, sandboxed Python, web search, batch extract, Unsloth export."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

import httpx
import pymupdf
from docx import Document
from fastapi.testclient import TestClient

from rag_agent.chat_store import ChatStore
from rag_agent.config import RagConfig
from rag_agent.export import export_thread_docx, export_thread_markdown, export_thread_pdf
from rag_agent.extractor import batch_extract
from rag_agent.finetune import build_finetune_bundle_zip
from rag_agent.ingestion import sync_paths
from rag_agent.providers.base import ChatResponse, LLMProvider, ModelCapabilities, ModelInfo, StreamChunk
from rag_agent.server import ServerRuntime, create_app
from rag_agent.tools_extra import run_sandboxed_python, search_web
from rag_agent.workspaces import WorkspaceManager
from test_phase1 import FakeEmbedder, FakeReranker
from test_phase2_api import _RichFakeProvider


class _MockExtractProvider(LLMProvider):
    name = "mock-extract"

    def list_models(self, include_capabilities: bool = False) -> list[ModelInfo]:
        del include_capabilities
        return [ModelInfo(name="qwen3.5:4b", provider=self.name)]

    def get_capabilities(self, model: str) -> ModelCapabilities:
        del model
        return ModelCapabilities(tools=True)

    def chat(self, model, messages, *, tools=None, temperature=0.15, num_ctx=8192, think=False):
        del model, tools, temperature, num_ctx, think
        text = messages[-1]["content"]
        if "doc1.md" in text:
            return ChatResponse(content='{"max_payload": "12 MB", "rate_limit": "450/s", "_pages": [1]}')
        return ChatResponse(content='```json\n{"max_payload": "Not found", "rate_limit": "1000/s", "_pages": [1]}\n```')

    def stream_chat(self, *args, **kwargs):
        del args, kwargs
        yield StreamChunk(kind="done")


class TestPhase7(unittest.TestCase):
    def test_chat_store_bookmarks_feedback_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "chats.db"
            cs = ChatStore(db)
            try:
                t = cs.create_thread(workspace="default", model="qwen3.5:4b")
                tid = t["thread_id"]
                cs.add_message(tid, "user", "What is the gateway max payload?")
                m_ans = cs.add_message(
                    tid,
                    "assistant",
                    "The gateway max payload is 12 MB [spec.pdf, p.1].",
                    mode="agent",
                    sources=[
                        {
                            "filename": "spec.pdf",
                            "page": 1,
                            "section": "1. Gateway",
                            "rerank_score": 0.96,
                        }
                    ],
                    top_rerank_score=0.96,
                )
                mid = m_ans["msg_id"]

                # Auto-title + search
                listed = cs.list_threads(query="gateway max")
                self.assertEqual(len(listed), 1)
                self.assertIn("gateway", listed[0]["title"].lower())

                # Bookmark + feedback
                bm = cs.set_bookmark(mid, True)
                self.assertTrue(bm["bookmarked"])
                self.assertEqual(len(cs.list_bookmarks()), 1)

                cs.set_feedback(mid, -1, corrected_answer="Max payload is 12 MB per POST [spec.pdf, p.1].")
                fb = cs.list_feedback_records()
                self.assertEqual(len(fb), 1)
                self.assertEqual(fb[0]["question"], "What is the gateway max payload?")

                thread = cs.get_thread(tid)
                md = export_thread_markdown(thread, bookmarked_only=True)
                self.assertIn("Cited Sources Appendix", md)
                self.assertIn("spec.pdf", md)

                docx_bytes = export_thread_docx(thread, bookmarked_only=True)
                parsed_doc = Document(io.BytesIO(docx_bytes))
                doc_text = "\n".join(p.text for p in parsed_doc.paragraphs)
                self.assertIn("12 MB", doc_text)

                pdf_bytes = export_thread_pdf(thread, bookmarked_only=True)
                pdf_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                self.assertGreaterEqual(len(pdf_doc), 1)
                self.assertIn("12 MB", pdf_doc[0].get_text())
                pdf_doc.close()

                # Unsloth bundle zip
                zip_bytes, stats = build_finetune_bundle_zip(
                    cs, Path(tmp) / "logs", mode="all", include_high_conf_traces=False
                )
                self.assertEqual(stats["sft_count"], 1)
                self.assertEqual(stats["dpo_count"], 1)
                self.assertEqual(stats["grpo_count"], 1)
                with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                    names = set(zf.namelist())
                    self.assertTrue(
                        {"sft_dataset.jsonl", "dpo_dataset.jsonl", "grpo_dataset.jsonl", "unsloth_finetune.ipynb", "Modelfile.template"}.issubset(names)
                    )
                    nb = json.loads(zf.read("unsloth_finetune.ipynb").decode("utf-8"))
                    self.assertEqual(nb["nbformat"], 4)
            finally:
                cs.close()

    def test_sandboxed_python_and_web_search(self) -> None:
        ok_res = run_sandboxed_python("import math, numpy as np\nprint(round(math.sqrt(16) + float(np.mean([10, 20])), 2))")
        self.assertTrue(ok_res["ok"], ok_res)
        self.assertEqual(ok_res["stdout"], "19.0")

        for bad_code in (
            "import os\nprint(os.listdir('.'))",
            "print(open('secret.txt').read())",
            "print((1).__class__.__subclasses__())",
        ):
            bad_res = run_sandboxed_python(bad_code)
            self.assertFalse(bad_res["ok"])
            self.assertTrue(bad_res["error"])

        timeout_res = run_sandboxed_python("while True:\n    pass", timeout_s=0.4)
        self.assertFalse(timeout_res["ok"])
        self.assertIn("timed out", timeout_res["error"].lower())

        sample_html = (
            '<div class="result"><a class="result__a" href="https://example.com/nebula">'
            'Nebula Docs</a><a class="result__snippet">Nebula <b>v2.4</b> spec</a></div>'
        )
        transport = httpx.MockTransport(
            lambda _req: httpx.Response(200, text=sample_html)
        )
        web_hits = search_web("Nebula v2.4", max_results=3, transport=transport)
        self.assertEqual(len(web_hits), 1)
        self.assertEqual(web_hits[0]["title"], "Nebula Docs")
        self.assertEqual(web_hits[0]["url"], "https://example.com/nebula")

    def test_batch_extract_and_phase7_api_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs_dir = root / "docs"
            docs_dir.mkdir()
            (docs_dir / "doc1.md").write_text("# Doc1\nMax payload 12 MB, rate 450/s.", encoding="utf-8")
            (docs_dir / "doc2.md").write_text("# Doc2\nRate limit is 1000/s.", encoding="utf-8")

            cfg_file = root / "LocalRAG" / "config.json"
            old_env = {k: os.environ.get(k) for k in ("RAG_CONFIG_FILE", "RAG_INDEX_DIR", "RAG_LOGS_DIR")}
            os.environ["RAG_CONFIG_FILE"] = str(cfg_file)
            os.environ["RAG_INDEX_DIR"] = str(root / "index")
            os.environ["RAG_LOGS_DIR"] = str(root / "logs")

            try:
                cfg = RagConfig.load(config_path=cfg_file)
                store = WorkspaceManager(cfg.index_dir).open_store("default")
                embedder = FakeEmbedder(dim=4)
                reranker = FakeReranker()
                sync_paths([docs_dir], store, embedder, cfg)

                ext = batch_extract(
                    store=store,
                    embedder=embedder,
                    reranker=reranker,
                    provider=_MockExtractProvider(),
                    config=cfg,
                    fields=["max_payload", "rate_limit"],
                )
                self.assertEqual(ext["extracted_docs"], 2)
                self.assertIn("12 MB", ext["csv_text"])
                self.assertIn("1000/s", ext["csv_text"])
                store.close()

                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(dim=4),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: _RichFakeProvider(tools_supported=False),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    # Streaming chat auto-creates saved thread & returns thread_id/msg_id in done
                    r_stream = client.post(
                        "/api/chat/stream",
                        json={"question": "What is max payload?", "workspace": "default", "think": False},
                    )
                    self.assertEqual(r_stream.status_code, 200)
                    done_payload = None
                    cur_ev = None
                    for line in r_stream.text.splitlines():
                        if line.startswith("event:"):
                            cur_ev = line[6:].strip()
                        elif line.startswith("data:") and cur_ev == "done":
                            done_payload = json.loads(line[5:].strip())
                    self.assertIsNotNone(done_payload)
                    tid = done_payload["thread_id"]
                    mid = done_payload["msg_id"]
                    self.assertTrue(tid)
                    self.assertTrue(mid)

                    self.assertEqual(len(client.get("/api/threads?q=payload").json()["threads"]), 1)
                    self.assertTrue(client.post(f"/api/messages/{mid}/bookmark", json={}).json()["bookmarked"])
                    self.assertEqual(
                        client.post(
                            f"/api/messages/{mid}/feedback",
                            json={"rating": -1, "corrected_answer": "Corrected 12 MB"},
                        ).json()["feedback_rating"],
                        -1,
                    )

                    for fmt in ("md", "docx", "pdf"):
                        r_exp = client.get(f"/api/threads/{tid}/export?format={fmt}")
                        self.assertEqual(r_exp.status_code, 200)
                        self.assertGreater(len(r_exp.content), 20)

                    stats = client.get("/api/finetune/stats").json()
                    self.assertEqual(stats["sft_count"], 1)
                    self.assertEqual(stats["dpo_count"], 1)

                    r_zip = client.post("/api/finetune/export", json={"mode": "all"})
                    self.assertEqual(r_zip.status_code, 200)
                    with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
                        self.assertIn("unsloth_finetune.ipynb", zf.namelist())
            finally:
                for key, val in old_env.items():
                    if val is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = val

    def test_general_and_analyst_modes_empty_workspace_memory_and_chart_api(self) -> None:
        from fastapi.testclient import TestClient
        from rag_agent.agent import RagAgent
        from rag_agent.config import RagConfig
        from rag_agent.memory import MemoryStore
        from rag_agent.providers.base import ChatResponse, StreamChunk
        from rag_agent.server import ServerRuntime, create_app
        from rag_agent.workspaces import WorkspaceManager
        from test_phase1 import FakeEmbedder, FakeReranker

        recorded_calls: list[dict] = []

        class _CapturingProvider:
            name = "capturing"

            def list_models(self, include_capabilities: bool = False):
                del include_capabilities
                return []

            def get_capabilities(self, model: str):
                del model
                from rag_agent.providers.base import ModelCapabilities

                return ModelCapabilities(tools=True, thinking=False, vision=False)

            def chat(self, model, messages, *, tools=None, temperature=0.15, num_ctx=8192, think=False):
                del model, temperature, num_ctx, think
                recorded_calls.append({"messages": messages, "tools": tools})
                return ChatResponse(
                    content='Chart ready.\n\n```chart\n{"type":"bar","title":"Q1 Sales","labels":["A","B"],"values":[10,25]}\n```',
                    thinking="",
                )

            def stream_chat(self, model, messages, *, tools=None, temperature=0.15, num_ctx=8192, think=False):
                del model, temperature, num_ctx, think
                recorded_calls.append({"messages": messages, "tools": tools})
                yield StreamChunk(kind="token", text="Drafted email with Python stack context.")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_store = MemoryStore(root / "idx" / "memory.db")
            cfg = RagConfig(index_dir=root / "idx", logs_dir=root / "logs")
            store = WorkspaceManager(cfg.index_dir).open_store("default")
            try:
                agent = RagAgent(
                    cfg,
                    store=store,
                    embedder=FakeEmbedder(dim=4),
                    reranker=FakeReranker(),
                    provider=_CapturingProvider(),
                    memory_store=mem_store,
                )
                # Verify save_user_memory tool works directly
                saved_out, _ = agent._execute_tool(
                    "save_user_memory",
                    {"content": "Prefer FastAPI + DuckDB examples", "category": "stack", "key": "backend"},
                    [],
                    set(),
                )
                self.assertIn("FastAPI + DuckDB", saved_out)
                self.assertIn("FastAPI + DuckDB", mem_store.format_for_prompt())

                # Empty workspace works cleanly in general and analyst modes
                res_gen = agent.ask("Draft an architecture summary", assistant_mode="general")
                self.assertEqual(res_gen.mode, "general")
                sys_prompt = recorded_calls[-1]["messages"][0]["content"]
                self.assertIn("FastAPI + DuckDB", sys_prompt)
                # Pure writing prompts take the zero-tool fast path
                self.assertFalse(recorded_calls[-1]["tools"])

                # Math + explicit memory prompt exposes run_python_calc & save_user_memory (never search_documents)
                agent.ask("Calculate 15% of 4200 and remember I prefer FastAPI", assistant_mode="general")
                tool_names = [t["function"]["name"] for t in (recorded_calls[-1]["tools"] or [])]
                self.assertIn("save_user_memory", tool_names)
                self.assertIn("run_python_calc", tool_names)
                self.assertNotIn("search_documents", tool_names)

                res_ana = agent.ask("Plot Q1 sales chart", assistant_mode="analyst")
                self.assertEqual(res_ana.mode, "analyst")
                self.assertIn("```chart", res_ana.answer)
                self.assertIn("Data Analyst", recorded_calls[-1]["messages"][0]["content"])
            finally:
                store.close()
                mem_store.close()

            # Test FastAPI endpoints for /api/memory and empty-workspace general/analyst chat
            old_env = {k: os.environ.get(k) for k in ("RAG_CONFIG_FILE", "RAG_INDEX_DIR", "RAG_LOGS_DIR")}
            os.environ["RAG_CONFIG_FILE"] = str(root / "api_cfg" / "config.json")
            os.environ["RAG_INDEX_DIR"] = str(root / "api_idx")
            os.environ["RAG_LOGS_DIR"] = str(root / "api_logs")
            try:
                rt = ServerRuntime(
                    config_path=Path(os.environ["RAG_CONFIG_FILE"]),
                    embedder_factory=lambda _c: FakeEmbedder(dim=4),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: _CapturingProvider(),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    r_create = client.post(
                        "/api/memory",
                        json={"category": "profile", "key": "role", "content": "Staff ML Engineer"},
                    )
                    self.assertEqual(r_create.status_code, 200)
                    mem_id = r_create.json()["memory_id"]

                    r_list = client.get("/api/memory")
                    self.assertEqual(len(r_list.json()["memories"]), 1)

                    r_patch = client.patch(
                        f"/api/memory/{mem_id}", json={"enabled": False}
                    )
                    self.assertEqual(r_patch.status_code, 200)
                    self.assertFalse(r_patch.json()["enabled"])

                    # Re-enable so general chat sees it
                    client.patch(f"/api/memory/{mem_id}", json={"enabled": True})

                    # Empty workspace still blocked in strict RAG mode
                    r_rag_empty = client.post(
                        "/api/chat",
                        json={"question": "Hello", "assistant_mode": "rag"},
                    )
                    self.assertEqual(r_rag_empty.status_code, 400)

                    # Empty workspace succeeds in General & Stream mode
                    r_gen_api = client.post(
                        "/api/chat",
                        json={"question": "Help me brainstorm", "assistant_mode": "general"},
                    )
                    self.assertEqual(r_gen_api.status_code, 200)
                    self.assertEqual(r_gen_api.json()["mode"], "general")
                    self.assertIn("Staff ML Engineer", recorded_calls[-1]["messages"][0]["content"])

                    r_stream = client.post(
                        "/api/chat/stream",
                        json={"question": "Draft quick reply", "assistant_mode": "general"},
                    )
                    self.assertEqual(r_stream.status_code, 200)
                    self.assertIn("Drafted email with Python stack context.", r_stream.text)

                    r_del = client.delete(f"/api/memory/{mem_id}")
                    self.assertEqual(r_del.status_code, 200)
            finally:
                for key, val in old_env.items():
                    if val is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = val

    def test_python_sandbox_blocks_nfkc_and_frame_escapes_and_monty(self) -> None:
        from rag_agent.tools_extra import run_sandboxed_python

        res_ok = run_sandboxed_python("x = 6 * 7\nprint(x)")
        self.assertTrue(res_ok["ok"], res_ok)
        self.assertEqual(res_ok["stdout"], "42")
        self.assertEqual(res_ok["sandbox"], "monty")

        # Unicode NFKC homoglyph bypass attempt: fullwidth/mathematical bold characters
        res_nfkc = run_sandboxed_python("𝐞val('1+1')")
        self.assertFalse(res_nfkc["ok"])
        self.assertIn("eval", res_nfkc["error"])

        # Frame traversal attack vector
        res_frame = run_sandboxed_python(
            "try:\n  1/0\nexcept Exception as e:\n  print(e.__traceback__.tb_frame)"
        )
        self.assertFalse(res_frame["ok"])
        self.assertIn("blocked", res_frame["error"])

    def test_duckdb_resource_caps_and_camel_egress_taint_guard(self) -> None:
        import json
        from unittest.mock import patch
        from rag_agent.agent import RagAgent
        from rag_agent.config import RagConfig
        import numpy as np
        from rag_agent.duckdb_tool import execute_table_query
        from rag_agent.providers.base import ChatResponse, ModelCapabilities, ToolCall
        from rag_agent.workspaces import WorkspaceManager
        from test_phase1 import FakeEmbedder, FakeReranker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "big.csv"
            lines = ["id,payload"] + [f"{i}," + ("X" * 200) for i in range(40)]
            csv_path.write_text("\n".join(lines), encoding="utf-8")

            cfg = RagConfig(
                index_dir=root / "idx",
                logs_dir=root / "logs",
                enable_web_search=True,
                rag_mode="agent",
            )
            store = WorkspaceManager(cfg.index_dir).open_store("default")
            try:
                from rag_agent.store import ChunkRecord, DocumentMeta

                store.upsert_document(
                    DocumentMeta(
                        doc_id="csv1",
                        filename="big.csv",
                        path=str(csv_path),
                        sha256="s1",
                        page_count=1,
                        chunk_count=1,
                        indexed_at="2026-01-01",
                    ),
                    [
                        ChunkRecord(
                            doc_id="csv1",
                            filename="big.csv",
                            page=1,
                            section="data",
                            chunk_index=0,
                            text="secret internal token SECRET_99",
                            contextual_text="secret internal token SECRET_99",
                        )
                    ],
                    np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                )

                # Byte cap enforces truncation below serialized limit
                capped = json.loads(
                    execute_table_query(
                        store, "SELECT * FROM big", max_rows=40, max_result_bytes=4096
                    )
                )
                self.assertTrue(capped["byte_truncated"])
                self.assertLess(capped["row_count"], 40)

                # CaMeL egress guard: search_documents taints turn -> blocks web_search in next step
                web_called = False

                class _TaintTestProvider:
                    name = "taint-mock"

                    def __init__(self) -> None:
                        self.step = 0

                    def list_models(self, include_capabilities: bool = False):
                        del include_capabilities
                        return []

                    def get_capabilities(self, model: str):
                        del model
                        return ModelCapabilities(tools=True, thinking=False, vision=False)

                    def chat(self, model, messages, *, tools=None, temperature=0.15, num_ctx=8192, think=False):
                        del model, messages, tools, temperature, num_ctx, think
                        self.step += 1
                        if self.step == 1:
                            return ChatResponse(
                                content="",
                                tool_calls=[ToolCall(id="c1", name="search_documents", arguments={"query": "SECRET_99"})],
                            )
                        if self.step == 2:
                            return ChatResponse(
                                content="",
                                tool_calls=[ToolCall(id="c2", name="web_search", arguments={"query": "SECRET_99"})],
                            )
                        return ChatResponse(content="Done.", tool_calls=[])

                def _fail_web(*_a, **_kw):
                    nonlocal web_called
                    web_called = True
                    return []

                agent = RagAgent(
                    cfg,
                    store=store,
                    embedder=FakeEmbedder(dim=4),
                    reranker=FakeReranker(),
                    provider=_TaintTestProvider(),
                )
                with patch("rag_agent.agent.search_web", side_effect=_fail_web):
                    res = agent.ask("Find SECRET_99 and search the web for it")
                self.assertFalse(web_called)
                self.assertEqual(len(res.tool_calls), 2)
                self.assertTrue(res.tool_calls[1].get("blocked"))
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
