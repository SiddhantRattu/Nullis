"""Phase 13 tests: Nullis v0.2.2 Phase 1 (DuckDB lockdown, llama-server white-box, Ettin-32M, store bit+int8)."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import duckdb
import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.duckdb_tool import _apply_duckdb_security_locks, execute_table_query  # noqa: E402
from rag_agent.ingestion import ChunkRecord, DocumentMeta  # noqa: E402
from rag_agent.providers.hf_local import (  # noqa: E402
    HFLocalProvider,
    LlamaServerManager,
    compute_safe_num_ctx,
    select_kv_cache_type,
)
from rag_agent.providers.openai_compat import OpenAICompatibleProvider  # noqa: E402
from rag_agent.reranker import (  # noqa: E402
    HfReranker,
    _apply_st_head,
    _load_safetensors_numpy,
    resolve_onnx_model,
)
from rag_agent.store import HybridStore  # noqa: E402


def _write_minimal_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Serialize float32 tensors into valid .safetensors format for unit tests."""
    header: dict[str, dict[str, object]] = {}
    body = bytearray()
    offset = 0
    for name, arr in tensors.items():
        f32 = np.asarray(arr, dtype=np.float32)
        raw = f32.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(f32.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        body.extend(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


class Phase1V022Tests(unittest.TestCase):
    def test_duckdb_final_lockdown_blocks_mutations_and_filesystem(self) -> None:
        conn = duckdb.connect(":memory:")
        try:
            conn.execute("CREATE TABLE sales AS SELECT 'Widget' AS item, 42 AS qty")
            _apply_duckdb_security_locks(conn)
            self.assertEqual(conn.execute("SELECT qty FROM sales").fetchall(), [(42,)])

            for stmt in (
                "RESET threads",
                "SET memory_limit = '1GB'",
                "ATTACH 'evil.duckdb' AS extra_db",
                "INSTALL httpfs",
                "LOAD httpfs",
                "SELECT * FROM read_csv('missing.csv')",
            ):
                with self.assertRaises(Exception, msg=f"Expected blocked SQL: {stmt}"):
                    conn.execute(stmt)
        finally:
            conn.close()

        # Verify full execute_table_query flow succeeds under locks
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "revenue.csv"
            csv_path.write_text("quarter,amount\nQ1,100\nQ2,250\n", encoding="utf-8")
            store = HybridStore(root / "index")
            try:
                meta = DocumentMeta(
                    doc_id="csv1",
                    filename="revenue.csv",
                    path=str(csv_path),
                    sha256="abc",
                    page_count=1,
                    chunk_count=1,
                    indexed_at="2026-12-05T00:00:00Z",
                )
                chunk = ChunkRecord(
                    doc_id="csv1",
                    filename="revenue.csv",
                    page=1,
                    section="schema",
                    chunk_index=0,
                    text="Dataset Summary",
                    contextual_text="Dataset Summary",
                )
                store.upsert_document(meta, [chunk], np.ones((1, 8), dtype=np.float32))
                res = json.loads(execute_table_query(store, "SELECT SUM(amount) AS total FROM revenue"))
                self.assertEqual(res["rows"][0]["total"], 350)
            finally:
                store.close()

    def test_hf_local_kv_cache_vram_ladder_and_llama_server_flags(self) -> None:
        self.assertEqual(select_kv_cache_type(Path("Qwen3-4B-Q4_K_M.gguf"), "auto"), "q8_0")
        self.assertEqual(select_kv_cache_type(Path("Meta-Llama-3-8B-Q4_K_M.gguf"), "auto"), "q4_0")
        self.assertEqual(select_kv_cache_type(Path("custom.gguf"), "f16"), "f16")

        model_bytes = 2500 * 1024 * 1024  # 2.5 GiB
        self.assertEqual(compute_safe_num_ctx(32768, None), 32768)
        self.assertEqual(compute_safe_num_ctx(4096, 100), 4096)
        self.assertEqual(compute_safe_num_ctx(32768, 5200, model_loaded=False, model_size_bytes=model_bytes), 32768)
        self.assertEqual(compute_safe_num_ctx(32768, 4200, model_loaded=False, model_size_bytes=model_bytes), 16384)
        self.assertEqual(compute_safe_num_ctx(32768, 3400, model_loaded=False, model_size_bytes=model_bytes), 8192)
        self.assertEqual(compute_safe_num_ctx(32768, 2800, model_loaded=False, model_size_bytes=model_bytes), 4096)
        # Loaded model uses remaining VRAM directly
        self.assertEqual(compute_safe_num_ctx(16384, 900, model_loaded=True), 8192)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt_dir = root / "rt"
            rt_dir.mkdir()
            exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
            (rt_dir / exe_name).write_bytes(b"")
            models_dir = root / "models"
            models_dir.mkdir()
            m4b = models_dir / "qwen3-4b-q4_k_m.gguf"
            m4b.write_bytes(b"gguf" * 100)

            spawned: list[list[str]] = []

            def _fake_popen(cmd, **kwargs):
                spawned.append(list(cmd))
                p = MagicMock()
                p.poll.return_value = None
                p.returncode = None
                return p

            fake_health = MagicMock(status_code=200)
            fake_httpx = MagicMock()
            fake_httpx.__enter__.return_value = fake_httpx
            fake_httpx.__exit__.return_value = False
            fake_httpx.get.return_value = fake_health

            mgr = LlamaServerManager()
            with (
                patch("rag_agent.providers.hf_local.subprocess.Popen", side_effect=_fake_popen),
                patch("rag_agent.providers.hf_local.httpx.Client", return_value=fake_httpx),
                patch("rag_agent.providers.hf_local.query_free_vram_mb", return_value=7000),
            ):
                mgr.ensure_running(m4b, num_ctx=16384, runtime_dir=rt_dir)
                self.assertIn("-ctk", spawned[0])
                self.assertEqual(spawned[0][spawned[0].index("-ctk") + 1], "q8_0")
                self.assertEqual(spawned[0][spawned[0].index("--flash-attn") + 1], "on")
                self.assertNotIn("--spec-type", spawned[0])

                # Adding spec_type must restart with --spec-type ngram-mod
                mgr.ensure_running(m4b, num_ctx=16384, runtime_dir=rt_dir, spec_type="ngram-mod")
                self.assertEqual(len(spawned), 2)
                self.assertEqual(spawned[1][spawned[1].index("--spec-type") + 1], "ngram-mod")
                st = mgr.status(rt_dir)
                self.assertEqual(st["kv_cache_type"], "q8_0")
                self.assertEqual(st["spec_type"], "ngram-mod")
                self.assertEqual(st["effective_num_ctx"], 16384)
                mgr.stop()

            # Mutual exclusion check for Issue #27972
            prov = HFLocalProvider(models_dir, active_model=m4b.name, runtime_dir=rt_dir)
            with self.assertRaises(ValueError):
                prov.chat(m4b.name, [{"role": "user", "content": "hi"}], n_probs=2, spec_type="ngram-mod")
            with self.assertRaises(ValueError):
                list(prov.stream_chat(m4b.name, [{"role": "user", "content": "hi"}], n_probs=2, spec_type="ngram-mod"))

    def test_openai_compat_forwards_cache_llguidance_and_native_n_probs(self) -> None:
        captured: list[dict] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": '{"ok": true}'},
                            "logprobs": {"content": [{"token": "{", "logprob": -0.05}]},
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                    "timings": {"cache_n": 18, "prompt_n": 2, "predicted_n": 5},
                },
            )

        prov = OpenAICompatibleProvider(
            base_url="http://127.0.0.1:9999/v1",
            transport=httpx.MockTransport(_handler),
        )
        schema = {"type": "json_schema", "json_schema": {"name": "out", "schema": {"type": "object"}}}
        res = prov.chat(
            "qwen3-4b",
            [{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "noop", "parameters": {"type": "object"}}}],
            cache_prompt=True,
            response_format=schema,
            n_probs=2,
        )
        self.assertEqual(captured[0]["cache_prompt"], True)
        self.assertEqual(captured[0]["response_format"], schema)
        self.assertEqual(captured[0]["n_probs"], 2)
        self.assertNotIn("logprobs", captured[0])
        self.assertEqual(res.usage["cache_n"], 18)
        self.assertEqual(res.logprobs[0]["token"], "{")

    def test_reranker_ettin32_preset_and_st_safetensors_head(self) -> None:
        self.assertEqual(RagConfig().reranker_model, "cross-encoder/ettin-reranker-32m-v1")
        repo32, file32 = resolve_onnx_model("cross-encoder/ettin-reranker-32m-v1")
        self.assertEqual(repo32, "cross-encoder/ettin-reranker-32m-v1")
        self.assertIn(file32, {"onnx/model_quint8_avx2.onnx", "onnx/model_qint8_arm64.onnx"})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sf1 = root / "dense1.safetensors"
            sf2 = root / "ln.safetensors"
            sf3 = root / "dense2.safetensors"
            _write_minimal_safetensors(sf1, {"linear.weight": np.eye(4, dtype=np.float32)})
            _write_minimal_safetensors(
                sf2,
                {
                    "norm.weight": np.ones(4, dtype=np.float32),
                    "norm.bias": np.zeros(4, dtype=np.float32),
                },
            )
            _write_minimal_safetensors(
                sf3,
                {
                    "linear.weight": np.array([[1.0, 0.5, -0.5, 0.25]], dtype=np.float32),
                    "linear.bias": np.array([0.1], dtype=np.float32),
                },
            )
            w1 = _load_safetensors_numpy(sf1)
            w2 = _load_safetensors_numpy(sf2)
            w3 = _load_safetensors_numpy(sf3)

            head = [
                {"kind": "pooling", "mode": "cls"},
                {"kind": "dense", "weight": w1["linear.weight"], "bias": None, "activation": "gelu"},
                {"kind": "layernorm", "weight": w2["norm.weight"], "bias": w2["norm.bias"], "eps": 1e-5},
                {"kind": "dense", "weight": w3["linear.weight"], "bias": w3["linear.bias"], "activation": "identity"},
            ]
            hidden = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
            logits = _apply_st_head(hidden, np.ones((2, 3), dtype=np.int64), head)
            self.assertEqual(logits.shape, (2, 1))
            self.assertFalse(np.isnan(logits).any())

            # Inject into HfReranker to verify 3D->2D scoring works end-to-end
            rr = HfReranker(RagConfig(reranker_model="cross-encoder/ettin-reranker-32m-v1"))
            fake_tok = MagicMock()
            fake_enc = MagicMock(ids=[1, 2, 3], attention_mask=[1, 1, 1], type_ids=[0, 0, 0])
            fake_tok.encode_batch.return_value = [fake_enc, fake_enc]
            fake_sess = MagicMock()
            fake_sess.run.return_value = [hidden]
            rr._session = fake_sess
            rr._tokenizer = fake_tok
            rr._input_names = {"input_ids", "attention_mask"}
            rr._st_head = head
            scores = rr._score_pairs([("q", "doc1"), ("q", "doc2")])
            self.assertEqual(scores.shape, (2,))
            self.assertFalse(np.isnan(scores).any())

    def test_store_fts_optimize_and_binary_int8_shortlist_cascade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = HybridStore(Path(tmp) / "index")
            try:
                store.binary_shortlist_threshold = 2
                embs = np.array(
                    [
                        [1.0, 0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [-1.0, -0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.9, 0.1, 0.0, 0.0, 0.0],
                    ],
                    dtype=np.float32,
                )
                chunks = [
                    ChunkRecord("d1", "a.md", 1, "s1", 0, "alpha target", "alpha target"),
                    ChunkRecord("d1", "a.md", 2, "s2", 1, "beta opposite", "beta opposite"),
                    ChunkRecord("d2", "b.md", 1, "s1", 0, "gamma neutral", "gamma neutral"),
                ]
                m1 = DocumentMeta("d1", "a.md", "a.md", "h1", 2, 2, "2026-12-05T00:00:00Z")
                m2 = DocumentMeta("d2", "b.md", "b.md", "h2", 1, 1, "2026-12-05T00:00:00Z")
                store.upsert_document(m1, chunks[:2], embs[:2])
                store.upsert_document(m2, chunks[2:], embs[2:])

                self.assertTrue(store.optimize_fts())
                if store._vec_enabled:
                    self.assertTrue(store._has_vec_bin_table())

                q = np.array([1.0, 0.85, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                hits = store.dense_search(q, top_k=2)
                self.assertTrue(len(hits) >= 1)
                self.assertEqual(hits[0]["text"], "alpha target")

                self.assertEqual(store.delete_documents(["d1"]), 1)
                hits_after = store.dense_search(q, top_k=2)
                self.assertEqual([h["filename"] for h in hits_after], ["b.md"])

                store.clear()
                self.assertFalse(store._has_vec_bin_table())
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
