"""Reproducible benchmark suite for Nullis v0.2.2.

Measures both deterministic core engine microbenchmarks (no external LLM required)
and live end-to-end RAG / 4-Pillar public evaluations when a local Ollama runtime is
available, writing structured results to `eval/results_performance.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_agent.agent import RagAgent
from rag_agent.citefix import calibrate_trust_score, verify_citations
from rag_agent.config import RagConfig
from rag_agent.duckdb_tool import execute_table_query
from rag_agent.eval import run_evaluation, run_four_pillar_benchmark
from rag_agent.export import export_thread_docx, export_thread_markdown, export_thread_pdf
from rag_agent.ingestion import ChunkRecord, DocumentMeta, sync_paths
from rag_agent.mcp_server import LocalMCPServer, verify_tool_schema_pins
from rag_agent.provenance import verify_exported_file
from rag_agent.sample_data import generate_sample_pdfs
from rag_agent.server.hardware import inspect_hardware
from rag_agent.server.runtime import ServerRuntime
from rag_agent.settings import save_user_settings
from rag_agent.store import HybridStore


def _summarize_ms(samples_s: list[float]) -> dict[str, float]:
    ms = sorted(s * 1000.0 for s in samples_s)
    if not ms:
        return {"runs": 0, "median_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0}
    p95_idx = min(len(ms) - 1, max(0, int(round(0.95 * (len(ms) - 1)))))
    return {
        "runs": len(ms),
        "median_ms": round(statistics.median(ms), 3),
        "mean_ms": round(statistics.mean(ms), 3),
        "p95_ms": round(ms[p95_idx], 3),
    }


def _time_fn(fn: Callable[[], Any], runs: int, warmup: int = 2) -> dict[str, Any]:
    last: Any = None
    for _ in range(warmup):
        last = fn()
    samples: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        last = fn()
        samples.append(time.perf_counter() - t0)
    return {"timing": _summarize_ms(samples), "last_result": last}


def run_engine_microbenchmarks() -> dict[str, Any]:
    """Run deterministic, zero-network engine microbenchmarks in temp workspaces."""
    results: dict[str, Any] = {}
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # 1. Quantized binary->float32 shortlist cascade vs full scan (2,000 x 768-dim vectors)
        vec_dir = root / "vec_bench"
        store_vec = HybridStore(vec_dir)
        try:
            n_docs = 20
            chunks_per_doc = 100
            dim = 768
            for d_idx in range(n_docs):
                chunks = [
                    ChunkRecord(
                        doc_id=f"doc-{d_idx}",
                        filename=f"doc_{d_idx}.txt",
                        page=(c_idx // 10) + 1,
                        section="sec",
                        chunk_index=c_idx,
                        text=f"Quarterly revenue ledger entry {d_idx}-{c_idx} alpha beta gamma",
                        contextual_text=f"Quarterly revenue ledger entry {d_idx}-{c_idx} alpha beta gamma",
                    )
                    for c_idx in range(chunks_per_doc)
                ]
                vecs = rng.normal(size=(chunks_per_doc, dim)).astype(np.float32)
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                vecs = vecs / np.maximum(norms, 1e-8)
                store_vec.upsert_document(
                    DocumentMeta(
                        doc_id=f"doc-{d_idx}",
                        filename=f"doc_{d_idx}.txt",
                        path=str(root / f"doc_{d_idx}.txt"),
                        sha256=f"sha-{d_idx}",
                        page_count=10,
                        chunk_count=chunks_per_doc,
                        indexed_at=datetime.now(timezone.utc).isoformat(),
                    ),
                    chunks,
                    vecs,
                )

            queries = rng.normal(size=(20, dim)).astype(np.float32)
            queries = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-8)

            # Warmup & exact scan timing
            store_vec.binary_shortlist_threshold = 100_000
            _ = store_vec.dense_search(queries[0], top_k=5)
            exact_times: list[float] = []
            exact_ids: list[set[int]] = []
            for q in queries:
                t0 = time.perf_counter()
                hits = store_vec.dense_search(q, top_k=5)
                exact_times.append(time.perf_counter() - t0)
                exact_ids.append({int(h["row_idx"]) for h in hits})

            # Binary shortlist cascade timing
            store_vec.binary_shortlist_threshold = 500
            _ = store_vec.dense_search(queries[0], top_k=5)
            cascade_times: list[float] = []
            overlap_scores: list[float] = []
            for q, ref in zip(queries, exact_ids):
                t0 = time.perf_counter()
                hits = store_vec.dense_search(q, top_k=5)
                cascade_times.append(time.perf_counter() - t0)
                got = {int(h["row_idx"]) for h in hits}
                overlap_scores.append(len(ref & got) / max(1, len(ref)))

            exact_stat = _summarize_ms(exact_times)
            cascade_stat = _summarize_ms(cascade_times)
            speedup = (
                round(exact_stat["median_ms"] / max(0.001, cascade_stat["median_ms"]), 2)
                if cascade_stat["median_ms"] > 0
                else 1.0
            )
            results["quantized_shortlist_cascade"] = {
                "corpus_chunks": n_docs * chunks_per_doc,
                "vector_dim": dim,
                "top_k": 5,
                "exact_median_ms": exact_stat["median_ms"],
                "exact_p95_ms": exact_stat["p95_ms"],
                "cascade_median_ms": cascade_stat["median_ms"],
                "cascade_p95_ms": cascade_stat["p95_ms"],
                "median_ms": cascade_stat["median_ms"],
                "p95_ms": cascade_stat["p95_ms"],
                "speedup_x": speedup,
                "top5_overlap": round(statistics.mean(overlap_scores), 3),
                "backend": store_vec.vector_backend,
            }

            # 2. Hybrid search (sqlite-vec + FTS5/BM25 RRF)
            hybrid_q_idx = [0]

            def _run_hybrid() -> int:
                idx = hybrid_q_idx[0] % len(queries)
                hybrid_q_idx[0] += 1
                hits = store_vec.hybrid_search("quarterly revenue ledger entry alpha", queries[idx])
                return len(hits)

            hyb = _time_fn(_run_hybrid, runs=20, warmup=2)
            results["hybrid_search_fts_vec"] = {
                **hyb["timing"],
                "corpus_chunks": n_docs * chunks_per_doc,
                "lexical_backend": store_vec.lexical_backend,
                "vector_backend": store_vec.vector_backend,
            }

            # 7. Local MCP RPC + Schema Pin verification on the same store
            mcp = LocalMCPServer(store_vec, config=RagConfig(), workspace="bench")

            def _run_mcp() -> bool:
                init_res = mcp.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
                pins = init_res["result"]["schemaPins"]
                _ = mcp.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                res = mcp.handle_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "exact_text_search", "arguments": {"pattern": "entry 10-5"}},
                    }
                )
                return verify_tool_schema_pins(pins) and not res["result"].get("isError", False)

            mcp_res = _time_fn(_run_mcp, runs=30, warmup=3)
            results["local_mcp_rpc"] = {
                **mcp_res["timing"],
                "verified_pins": bool(mcp_res["last_result"]),
            }
        finally:
            store_vec.close()

        # 3. Read-only DuckDB SQL over a 10,000-row financial ledger CSV
        csv_path = root / "ledger_10k.csv"
        depts = ["Cloud", "Enterprise", "Compliance", "Research"]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["tx_id", "department", "quarter", "debit", "credit"])
            for i in range(10_000):
                amt = round(100.0 + (i % 97) * 12.5, 2)
                w.writerow([f"TX-{i:05d}", depts[i % len(depts)], f"Q{(i % 4) + 1}", amt, amt])

        duck_store = HybridStore(root / "duck_store")
        try:
            duck_vec = rng.normal(size=(1, 8)).astype(np.float32)
            duck_store.upsert_document(
                DocumentMeta(
                    doc_id="ledger-csv",
                    filename="ledger_10k.csv",
                    path=str(csv_path),
                    sha256="sha-csv",
                    page_count=1,
                    chunk_count=1,
                    indexed_at=datetime.now(timezone.utc).isoformat(),
                ),
                [
                    ChunkRecord(
                        doc_id="ledger-csv",
                        filename="ledger_10k.csv",
                        page=1,
                        section="table",
                        chunk_index=0,
                        text="Dataset Summary: 10000 rows",
                        contextual_text="Dataset Summary: 10000 rows",
                    )
                ],
                duck_vec,
            )

            sql = "SELECT department, quarter, COUNT(*) AS rows, ROUND(SUM(debit), 2) AS total_debit FROM ledger_10k GROUP BY department, quarter ORDER BY department, quarter"
            duck_res = _time_fn(lambda: execute_table_query(duck_store, sql), runs=10, warmup=1)
            results["duckdb_readonly_sql"] = {
                **duck_res["timing"],
                "rows_queried": 10_000,
                "groups_returned": len(json.loads(duck_res["last_result"]).get("rows") or []),
            }
        finally:
            duck_store.close()

        # 4. CiteFix citation verification + conformal Trust Score calibration
        sample_sources = [
            {
                "filename": "nebula_architecture_spec.pdf",
                "page": 1,
                "rerank_score": 0.91,
                "text": "Maximum payload size is 12 MB per HTTP POST request and tenant rate limit is 450 requests/sec.",
            },
            {
                "filename": "nebula_ops_runbook.pdf",
                "page": 1,
                "rerank_score": 0.74,
                "text": "Scale worker concurrency from 8 to 16 when ERR-ING-429 triggers above 85% burst queue depth.",
            },
        ]
        sample_ans = (
            "The Ingestion Gateway caps payload size at 12 MB with 450 requests/sec per tenant [nebula_architecture_spec.pdf, p.1]. "
            "If ERR-ING-429 triggers above 85% capacity, scale concurrency from 8 to 16 workers [nebula_ops_runbook.pdf, p.1]."
        )

        def _run_citefix() -> str:
            cv = verify_citations(sample_ans, sample_sources)
            ts = calibrate_trust_score(sample_sources, cv)
            return str(ts["tier"])

        cf_res = _time_fn(_run_citefix, runs=50, warmup=5)
        results["citefix_trust_calibration"] = {
            **cf_res["timing"],
            "trust_tier": cf_res["last_result"],
        }

        # 5. Cross-modal prose-vs-DuckDB reconciliation + temporal clause diff (Nullis Pro, optional)
        try:
            from nullis_pro.reconcile import diff_document_versions, reconcile_prose_vs_tables
        except ImportError:
            diff_document_versions = None
            reconcile_prose_vs_tables = None

        if reconcile_prose_vs_tables is not None and diff_document_versions is not None:
            rec_csv = root / "q4_financials.csv"
            with rec_csv.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["account", "quarter", "debit", "credit"])
                w.writerow(["Operating Expense", "Q4", 2400000.0, 2400000.0])
                w.writerow(["Cloud Infrastructure", "Q4", 850000.0, 850000.0])
            rec_store = HybridStore(root / "rec_store")
            try:
                rec_vec1 = rng.normal(size=(1, 8)).astype(np.float32)
                rec_store.upsert_document(
                    DocumentMeta(
                        doc_id="fin-csv",
                        filename="q4_financials.csv",
                        path=str(rec_csv),
                        sha256="sha-f1",
                        page_count=1,
                        chunk_count=1,
                        indexed_at=datetime.now(timezone.utc).isoformat(),
                    ),
                    [
                        ChunkRecord(
                            doc_id="fin-csv",
                            filename="q4_financials.csv",
                            page=1,
                            section="table",
                            chunk_index=0,
                            text="Dataset Summary q4_financials",
                            contextual_text="Dataset Summary q4_financials",
                        )
                    ],
                    rec_vec1,
                )
                # Ingest v1 then supersede with v2 (20 clauses)
                v1_clauses = "\n".join(
                    f"Section {i}.1 Liability and SLA Clause {i}: Vendor shall maintain {99 + (i % 2) * 0.9}% uptime and cap liability at ${i * 10000}."
                    for i in range(1, 21)
                )
                v2_clauses = "\n".join(
                    f"Section {i}.1 Liability and SLA Clause {i}: Vendor shall maintain {99.95 if i == 5 else 99 + (i % 2) * 0.9}% uptime and cap liability at ${i * (20000 if i % 4 == 0 else 10000)}."
                    for i in range(1, 21)
                )
                rec_store.upsert_document(
                    DocumentMeta(
                        doc_id="msa-doc",
                        filename="msa_contract.md",
                        path=str(root / "msa_contract.md"),
                        sha256="sha-v1",
                        page_count=1,
                        chunk_count=1,
                        indexed_at=datetime.now(timezone.utc).isoformat(),
                    ),
                    [
                        ChunkRecord(
                            doc_id="msa-doc",
                            filename="msa_contract.md",
                            page=1,
                            section="clauses",
                            chunk_index=0,
                            text=v1_clauses,
                            contextual_text=v1_clauses,
                        )
                    ],
                    rng.normal(size=(1, 8)).astype(np.float32),
                    keep_history=True,
                )
                rec_store.upsert_document(
                    DocumentMeta(
                        doc_id="msa-doc",
                        filename="msa_contract.md",
                        path=str(root / "msa_contract.md"),
                        sha256="sha-v2",
                        page_count=1,
                        chunk_count=1,
                        indexed_at=datetime.now(timezone.utc).isoformat(),
                    ),
                    [
                        ChunkRecord(
                            doc_id="msa-doc",
                            filename="msa_contract.md",
                            page=1,
                            section="clauses",
                            chunk_index=0,
                            text=f"Q4 Operating Expense totaled $2,400,000 while Cloud Infrastructure was $999,000.\n{v2_clauses}",
                            contextual_text=f"Q4 Operating Expense totaled $2,400,000.\n{v2_clauses}",
                        )
                    ],
                    rng.normal(size=(1, 8)).astype(np.float32),
                    keep_history=True,
                )

                def _run_reconcile_diff() -> int:
                    rep = reconcile_prose_vs_tables(rec_store)
                    diff = diff_document_versions(rec_store, "msa-doc")
                    return len(rep.get("findings") or []) + len(diff.get("changes") or [])

                rd_res = _time_fn(_run_reconcile_diff, runs=20, warmup=2)
                results["reconcile_and_clause_diff"] = {
                    **rd_res["timing"],
                    "clauses_compared": 20,
                }
            finally:
                rec_store.close()

        # 6. EU AI Act Art. 50 Ed25519 sign + verify across MD, DOCX, PDF
        key_dir = root / "prov_keys"
        thread_obj = {
            "id": "bench-thread-1",
            "title": "EU AI Act Art 50 Verification",
            "workspace": "bench",
            "model": "qwen3.5:4b",
            "messages": [
                {"role": "user", "content": "Summarize gateway limits.", "bookmarked": False},
                {
                    "role": "assistant",
                    "content": "Maximum payload size is 12 MB [nebula_architecture_spec.pdf, p.1].",
                    "sources": sample_sources[:1],
                    "bookmarked": True,
                },
            ],
        }
        prov_meta = {
            "workspace": "bench",
            "model": "qwen3.5:4b",
            "source_hashes": {"nebula_architecture_spec.pdf": "abc123"},
            "citefix_support_rate": 1.0,
        }

        def _run_provenance() -> bool:
            md_path = root / "export_bench.md"
            docx_path = root / "export_bench.docx"
            pdf_path = root / "export_bench.pdf"
            md_path.write_text(
                export_thread_markdown(thread_obj, art50_footer=True, sign_provenance=True, provenance_meta=prov_meta, key_dir=key_dir),
                encoding="utf-8",
            )
            docx_path.write_bytes(
                export_thread_docx(thread_obj, art50_footer=True, sign_provenance=True, provenance_meta=prov_meta, key_dir=key_dir)
            )
            pdf_path.write_bytes(
                export_thread_pdf(thread_obj, art50_footer=True, sign_provenance=True, provenance_meta=prov_meta, key_dir=key_dir)
            )
            return (
                verify_exported_file(md_path)["valid"]
                and verify_exported_file(docx_path)["valid"]
                and verify_exported_file(pdf_path)["valid"]
            )

        prov_res = _time_fn(_run_provenance, runs=12, warmup=2)
        results["eu_ai_act_ed25519_provenance"] = {
            **prov_res["timing"],
            "formats": ["md", "docx", "pdf"],
            "all_verified": bool(prov_res["last_result"]),
        }

    return results


def _compact_hardware(hw: dict[str, Any]) -> dict[str, Any]:
    gpus = hw.get("gpus") or []
    gpu0 = gpus[0] if gpus else {}
    ram = hw.get("ram") or {}
    kv = hw.get("ollama_kv_cache") or {}
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": hw.get("cpu_count"),
        "ram_total_gb": ram.get("total_gb"),
        "gpu_name": gpu0.get("name"),
        "gpu_vram_mb": gpu0.get("vram_total_mb"),
        "ollama_flash_attention": kv.get("flash_attention"),
        "ollama_kv_cache_type": kv.get("kv_cache_type"),
    }


def run_live_llm_benchmarks(*, think: bool = False, rag_mode: str = "direct") -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]:
    """Run live Sample QA ablation + 4-Pillar suite in isolated temp directories."""
    base_cfg = RagConfig.load()
    # Keep benchmark fast & deterministic unless --think requested
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        cfg_file = tmp_root / "config.json"
        index_dir = tmp_root / "index"
        old_index_env = os.environ.get("RAG_INDEX_DIR")
        old_logs_env = os.environ.get("RAG_LOGS_DIR")
        os.environ["RAG_INDEX_DIR"] = str(index_dir)
        os.environ["RAG_LOGS_DIR"] = str(tmp_root / "logs")
        save_user_settings(
            {
                "provider": base_cfg.provider,
                "ollama_host": base_cfg.ollama_host,
                "openai_base_url": base_cfg.openai_base_url,
                "openai_api_key": base_cfg.openai_api_key,
                "llm_model": base_cfg.llm_model,
                "hf_models_dir": str(base_cfg.hf_models_dir),
                "hf_n_gpu_layers": base_cfg.hf_n_gpu_layers,
                "hf_token": base_cfg.hf_token,
                "embed_provider": base_cfg.embed_provider,
                "embed_model": base_cfg.embed_model,
                "embed_device": base_cfg.embed_device,
                "reranker_model": base_cfg.reranker_model,
                "reranker_device": base_cfg.reranker_device,
                "num_ctx": base_cfg.num_ctx,
                "rag_mode": rag_mode,
                "temperature": 0.0,
                "think": bool(think),
                "active_workspace": "bench",
            },
            cfg_file,
        )
        rt = ServerRuntime(config_path=cfg_file)
        cfg = rt.load_config()
        try:
            provider = rt.create_provider(cfg)
            config_meta = {
                "provider": cfg.provider,
                "llm_model": cfg.llm_model,
                "rag_mode": cfg.rag_mode,
                "embed_provider": cfg.embed_provider,
                "embed_model": cfg.embed_model,
                "reranker_model": cfg.reranker_model,
                "reranker_device": cfg.reranker_device,
                "num_ctx": cfg.num_ctx,
                "think": cfg.think,
            }
            try:
                models = provider.list_models()
                is_alive = bool(models) or True
            except Exception:
                is_alive = False
            if not is_alive:
                return None, None, config_meta

            # 1. Sample QA + Baseline comparison
            t_sync = time.perf_counter()
            print("  [3a] Syncing sample PDFs...", flush=True)
            docs = generate_sample_pdfs(tmp_root / "samples")
            store = rt.open_store(cfg, "bench")
            try:
                embedder = rt.create_embedder(cfg)
                reranker = rt.get_reranker(cfg)
                sync_paths(docs, store, embedder, cfg)
                print(f"  [3b] Running Sample QA + baseline (8 questions, {time.perf_counter() - t_sync:.1f}s ingest)...", flush=True)
                agent = RagAgent(cfg, store, embedder, reranker, provider)
                t_qa = time.perf_counter()
                qa_raw = run_evaluation(
                    agent,
                    eval_file=REPO_ROOT / "eval" / "sample_questions.json",
                    compare_baseline=True,
                    quiet=True,
                )
                print(f"  [3b] Sample QA finished in {time.perf_counter() - t_qa:.1f}s.", flush=True)
                details = qa_raw.get("details") or []
                rag_lat = [float(d["rag_latency_s"]) for d in details if d.get("rag_latency_s") is not None]
                base_lat = [float(d["baseline_latency_s"]) for d in details if d.get("baseline_latency_s") is not None]
                sample_qa = {
                    "model": qa_raw.get("model"),
                    "think": qa_raw.get("think"),
                    "retrieval": qa_raw.get("retrieval"),
                    "qa": qa_raw.get("qa"),
                    "latency_s": {
                        "rag_mean": round(statistics.mean(rag_lat), 2) if rag_lat else None,
                        "rag_median": round(statistics.median(rag_lat), 2) if rag_lat else None,
                        "baseline_mean": round(statistics.mean(base_lat), 2) if base_lat else None,
                        "baseline_median": round(statistics.median(base_lat), 2) if base_lat else None,
                    },
                }
            finally:
                store.close()

            # 2. 4-Pillar Public Suite
            print("  [3c] Running 4-Pillar Public Suite (12 questions across 4 domains)...", flush=True)
            t_pil = time.perf_counter()
            pillars_raw = run_four_pillar_benchmark(rt, compare_baseline=False)
            print(f"  [3c] 4-Pillar Suite finished in {time.perf_counter() - t_pil:.1f}s.", flush=True)
            pillar_summaries: list[dict[str, Any]] = []
            for p in pillars_raw.get("pillars") or []:
                ret = p.get("retrieval") or {}
                qa = p.get("qa") or {}
                dets = p.get("details") or []
                lats = [float(d["rag_latency_s"]) for d in dets if d.get("rag_latency_s") is not None]
                pillar_summaries.append(
                    {
                        "pillar": p.get("pillar"),
                        "name": p.get("name"),
                        "count": qa.get("total"),
                        "dense_recall_at_5": round(float(ret.get("dense_recall_at_5") or 0.0), 4),
                        "reranked_recall_at_5": round(float(ret.get("reranked_recall_at_5") or 0.0), 4),
                        "reranked_mrr_at_5": round(float(ret.get("reranked_mrr_at_5") or 0.0), 4),
                        "pass_rate": round(float(qa.get("pass_rate") or 0.0), 4),
                        "answerable_keyword_acc": round(float(qa.get("answerable_keyword_acc") or 0.0), 4),
                        "citation_rate": round(float(qa.get("citation_rate") or 0.0), 4),
                        "citation_support_rate": round(float(qa.get("citation_support_rate") or 0.0), 4),
                        "refusal_acc": round(float(qa.get("refusal_acc") or 0.0), 4),
                        "avg_latency_s": round(statistics.mean(lats), 2) if lats else None,
                    }
                )
            four_pillars = {
                "model": pillars_raw.get("model"),
                "overall": pillars_raw.get("overall"),
                "pillars": pillar_summaries,
            }
            return sample_qa, four_pillars, config_meta
        finally:
            if old_index_env is None:
                os.environ.pop("RAG_INDEX_DIR", None)
            else:
                os.environ["RAG_INDEX_DIR"] = old_index_env
            if old_logs_env is None:
                os.environ.pop("RAG_LOGS_DIR", None)
            else:
                os.environ["RAG_LOGS_DIR"] = old_logs_env


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Nullis v0.2.2 benchmark suite.")
    parser.add_argument("--skip-llm", action="store_true", help="Run engine microbenchmarks only.")
    parser.add_argument("--think", action="store_true", help="Enable model thinking mode for live evals.")
    parser.add_argument("--rag-mode", default="direct", choices=["direct", "auto", "agent"], help="RAG mode for live evals.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "eval" / "results_performance.json",
        help="Destination JSON path.",
    )
    args = parser.parse_args()

    print("[1/3] Inspecting hardware...", flush=True)
    hw = _compact_hardware(inspect_hardware())

    print("[2/3] Running deterministic engine microbenchmarks...", flush=True)
    micro = run_engine_microbenchmarks()

    sample_qa: dict[str, Any] | None = None
    four_pillars: dict[str, Any] | None = None
    cfg_meta: dict[str, Any] = {}
    if not args.skip_llm:
        print(f"[3/3] Running live LLM Sample QA & 4-Pillar benchmarks (think={args.think}, rag_mode={args.rag_mode})...", flush=True)
        sample_qa, four_pillars, cfg_meta = run_live_llm_benchmarks(think=args.think, rag_mode=args.rag_mode)
        if sample_qa is None:
            print("  ! Local LLM provider offline; skipped live LLM evaluations.", flush=True)
    else:
        print("[3/3] --skip-llm set; skipped live LLM evaluations.", flush=True)

    payload = {
        "metadata": {
            "version": "0.2.2",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "hardware": hw,
            "config": cfg_meta,
        },
        "sample_qa": sample_qa,
        "four_pillars": four_pillars,
        "engine_microbenchmarks": micro,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote benchmark report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
