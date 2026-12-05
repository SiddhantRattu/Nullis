"""Step 5 evaluation harness: retrieval benchmark + baseline vs. Agentic RAG."""

from __future__ import annotations

import gc
import json
import re
import tempfile
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from rag_agent.agent import RagAgent, serialize_sources
from rag_agent.citefix import verify_citations
from rag_agent.config import RagConfig, is_packaged_windows_app, resolve_bundled_eval_dir
from rag_agent.ingestion import sync_paths
from rag_agent.store import HybridStore

_REFUSAL_MARKERS = (
    "not found",
    "not mentioned",
    "no information",
    "does not contain",
    "do not contain",
    "not specified",
    "not provided",
    "cannot find",
    "could not find",
    "don't know",
    "do not know",
    "not in the indexed",
    "unable to find",
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _keyword_coverage(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    ans_norm = _norm(answer)
    hits = sum(1 for kw in expected_keywords if _norm(kw) in ans_norm)
    return hits / len(expected_keywords)


def _has_citation(answer: str, expected_sources: list[str]) -> bool:
    if not expected_sources:
        return True
    ans_lower = answer.lower()
    return any(src.lower() in ans_lower for src in expected_sources)


def _is_refusal(answer: str) -> bool:
    ans_lower = answer.lower()
    return any(marker in ans_lower for marker in _REFUSAL_MARKERS)


def _retrieval_hit(
    chunks: list[dict[str, Any]],
    expected_sources: list[str],
) -> tuple[bool, float]:
    """Return (all_expected_sources_in_top_k, reciprocal_rank_of_first_expected)."""
    if not expected_sources:
        return True, 1.0
    filenames = [c["filename"] for c in chunks]
    found_all = all(src in filenames for src in expected_sources)
    mrr = 0.0
    for rank, fname in enumerate(filenames, start=1):
        if fname in expected_sources:
            mrr = 1.0 / rank
            break
    return found_all, mrr


def classify_rag_error(
    retrieval_hit: bool,
    kw_in_context: float,
    rag_pass: bool,
    unanswerable: bool,
    citation_check: dict[str, Any] | None = None,
) -> str:
    """Classify outcome into 3 failure tiers: retrieval_error, reasoning_error, hallucination."""
    if rag_pass:
        return "pass"
    if unanswerable:
        return "hallucination"
    if not retrieval_hit or kw_in_context < 0.5:
        return "retrieval_error"
    if citation_check and int(citation_check.get("unsupported_count", 0)) > 0:
        return "hallucination"
    return "reasoning_error"


def run_evaluation(
    agent: RagAgent,
    eval_file: Path | None = None,
    compare_baseline: bool = False,
    console: Console | None = None,
    *,
    questions_data: list[dict[str, Any]] | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run retrieval ablation + end-to-end QA evaluation."""
    console = console or Console(quiet=quiet)
    if questions_data is not None:
        raw_questions = questions_data
    elif eval_file is not None:
        raw_questions = json.loads(eval_file.read_text(encoding="utf-8"))
    else:
        raise ValueError("Either eval_file or questions_data must be provided.")
    if isinstance(raw_questions, dict) and isinstance(raw_questions.get("questions"), list):
        questions = raw_questions["questions"]
    else:
        questions = raw_questions
    if not isinstance(questions, list) or not questions or not all(
        isinstance(item, dict) and "question" in item for item in questions
    ):
        raise ValueError(
            "Evaluation dataset must be a non-empty JSON list of objects containing 'question' fields."
        )
    cfg = agent.config

    retrieval_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []

    for idx, item in enumerate(questions, start=1):
        qid = str(item.get("id") or f"q{idx}")
        question = item["question"]
        expected_sources = item.get("expected_sources", [])
        expected_keywords = item.get("expected_keywords", [])
        unanswerable = bool(item.get("unanswerable", False))

        retrieval_hit_ok = True
        kw_in_ctx_val = 1.0
        if not unanswerable:
            q_vec = agent.embedder.embed_query(question)
            dense_top = agent.store.dense_search(q_vec, cfg.final_top_k)
            hybrid_top = agent.store.hybrid_search(
                query=question,
                query_vec=q_vec,
                dense_top_k=cfg.dense_top_k,
                bm25_top_k=cfg.bm25_top_k,
                rrf_top_k=cfg.final_top_k,
            )
            rerank_cands = agent.store.hybrid_search(
                query=question,
                query_vec=q_vec,
                dense_top_k=cfg.dense_top_k,
                bm25_top_k=cfg.bm25_top_k,
                rrf_top_k=cfg.rerank_candidates,
            )
            reranked_top = agent.reranker.rerank(
                query=question, candidates=rerank_cands, top_k=cfg.final_top_k
            )

            d_hit, d_mrr = _retrieval_hit(dense_top, expected_sources)
            h_hit, h_mrr = _retrieval_hit(hybrid_top, expected_sources)
            r_hit, r_mrr = _retrieval_hit(reranked_top, expected_sources)

            # Keyword presence in reranked top-k context
            joined_rerank = "\n".join(c["text"] for c in reranked_top)
            kw_in_context = _keyword_coverage(joined_rerank, expected_keywords)
            retrieval_hit_ok = bool(r_hit)
            kw_in_ctx_val = float(kw_in_context)

            retrieval_rows.append(
                {
                    "id": qid,
                    "dense_hit": d_hit,
                    "dense_mrr": d_mrr,
                    "hybrid_hit": h_hit,
                    "hybrid_mrr": h_mrr,
                    "rerank_hit": r_hit,
                    "rerank_mrr": r_mrr,
                    "rerank_kw_coverage": kw_in_context,
                    "top_rerank_score": reranked_top[0]["rerank_score"]
                    if reranked_top
                    else 0.0,
                }
            )

        baseline_ans = ""
        baseline_kw = 0.0
        baseline_refusal = False
        baseline_lat = 0.0
        if compare_baseline:
            baseline_ans, baseline_lat = agent.ask_baseline(question)
            if unanswerable:
                baseline_refusal = _is_refusal(baseline_ans)
            else:
                baseline_kw = _keyword_coverage(baseline_ans, expected_keywords)

        rag_res = agent.ask(question, log_trace=True)
        cite_check = (
            verify_citations(
                rag_res.answer,
                serialize_sources(rag_res.retrieved_chunks),
                reranker=agent.reranker,
            )
            if rag_res.retrieved_chunks
            else {"total_citations": 0, "supported_count": 0, "unsupported_count": 0, "support_rate": 1.0, "claims": []}
        )
        if unanswerable:
            rag_pass = _is_refusal(rag_res.answer)
            rag_kw = 1.0 if rag_pass else 0.0
            rag_cited = True
        else:
            rag_kw = _keyword_coverage(rag_res.answer, expected_keywords)
            rag_cited = _has_citation(rag_res.answer, expected_sources)
            rag_pass = rag_kw >= 0.75 and rag_cited

        err_type = classify_rag_error(
            retrieval_hit_ok, kw_in_ctx_val, rag_pass, unanswerable, cite_check
        )

        qa_rows.append(
            {
                "id": qid,
                "question": question,
                "unanswerable": unanswerable,
                "rag_pass": rag_pass,
                "error_type": err_type,
                "citation_support_rate": cite_check["support_rate"],
                "rag_kw_score": rag_kw,
                "rag_cited": rag_cited,
                "rag_steps": len(rag_res.tool_calls),
                "rag_top_rerank": rag_res.top_rerank_score,
                "rag_latency_s": rag_res.latency_s,
                "rag_answer": rag_res.answer,
                "baseline_kw_score": baseline_kw,
                "baseline_refusal": baseline_refusal,
                "baseline_latency_s": baseline_lat,
                "baseline_answer": baseline_ans,
            }
        )

    # Render Retrieval Table
    if retrieval_rows:
        n_ret = len(retrieval_rows)
        ret_table = Table(title="Stage 1 vs Stage 2 Retrieval Benchmark (Top-5)")
        ret_table.add_column("Pipeline")
        ret_table.add_column("Source Recall@5", justify="right")
        ret_table.add_column("MRR@5", justify="right")
        ret_table.add_column("Keyword Recall@5", justify="right")

        ret_table.add_row(
            "Dense Only (nomic-embed-text)",
            f"{sum(r['dense_hit'] for r in retrieval_rows) / n_ret:.2%}",
            f"{sum(r['dense_mrr'] for r in retrieval_rows) / n_ret:.3f}",
            "-",
        )
        ret_table.add_row(
            "Hybrid (Dense + BM25 RRF)",
            f"{sum(r['hybrid_hit'] for r in retrieval_rows) / n_ret:.2%}",
            f"{sum(r['hybrid_mrr'] for r in retrieval_rows) / n_ret:.3f}",
            "-",
        )
        ret_table.add_row(
            f"Hybrid + Reranker ({cfg.reranker_model})",
            f"{sum(r['rerank_hit'] for r in retrieval_rows) / n_ret:.2%}",
            f"{sum(r['rerank_mrr'] for r in retrieval_rows) / n_ret:.3f}",
            f"{sum(r['rerank_kw_coverage'] for r in retrieval_rows) / n_ret:.2%}",
        )
        console.print(ret_table)

    # Render QA Table
    qa_table = Table(title=f"End-to-End Agent Evaluation ({cfg.llm_model}, think={cfg.think})")
    qa_table.add_column("ID")
    qa_table.add_column("Type")
    if compare_baseline:
        qa_table.add_column("Baseline", justify="right")
    qa_table.add_column("RAG Score", justify="right")
    qa_table.add_column("Cited", justify="center")
    qa_table.add_column("Tools", justify="right")
    qa_table.add_column("Rerank", justify="right")
    qa_table.add_column("Status", justify="center")

    for r in qa_rows:
        qtype = "Unanswerable" if r["unanswerable"] else "Answerable"
        rag_metric = (
            "Refused"
            if (r["unanswerable"] and r["rag_pass"])
            else ("Hallucinated" if r["unanswerable"] else f"{r['rag_kw_score']:.0%}")
        )
        status = "[green]PASS[/green]" if r["rag_pass"] else "[red]FAIL[/red]"
        row = [r["id"], qtype]
        if compare_baseline:
            b_metric = (
                "Refused"
                if (r["unanswerable"] and r["baseline_refusal"])
                else (
                    "Hallucinated"
                    if r["unanswerable"]
                    else f"{r['baseline_kw_score']:.0%}"
                )
            )
            row.append(b_metric)
        row.extend(
            [
                rag_metric,
                "Y" if r["rag_cited"] else "N",
                str(r["rag_steps"]),
                f"{r['rag_top_rerank']:.2f}",
                status,
            ]
        )
        qa_table.add_row(*row)
    console.print(qa_table)

    ans_rows = [r for r in qa_rows if not r["unanswerable"]]
    unans_rows = [r for r in qa_rows if r["unanswerable"]]
    summary = {
        "model": cfg.llm_model,
        "think": cfg.think,
        "retrieval": {
            "count": len(retrieval_rows),
            "dense_recall_at_5": (
                sum(r["dense_hit"] for r in retrieval_rows) / len(retrieval_rows)
                if retrieval_rows
                else 0.0
            ),
            "hybrid_recall_at_5": (
                sum(r["hybrid_hit"] for r in retrieval_rows) / len(retrieval_rows)
                if retrieval_rows
                else 0.0
            ),
            "reranked_recall_at_5": (
                sum(r["rerank_hit"] for r in retrieval_rows) / len(retrieval_rows)
                if retrieval_rows
                else 0.0
            ),
            "reranked_mrr_at_5": (
                sum(r["rerank_mrr"] for r in retrieval_rows) / len(retrieval_rows)
                if retrieval_rows
                else 0.0
            ),
            "reranked_keyword_recall_at_5": (
                sum(r["rerank_kw_coverage"] for r in retrieval_rows) / len(retrieval_rows)
                if retrieval_rows
                else 0.0
            ),
        },
        "qa": {
            "total": len(qa_rows),
            "pass_rate": sum(1 for r in qa_rows if r["rag_pass"]) / len(qa_rows)
            if qa_rows
            else 0.0,
            "answerable_keyword_acc": (
                sum(r["rag_kw_score"] for r in ans_rows) / len(ans_rows)
                if ans_rows
                else 0.0
            ),
            "citation_rate": (
                sum(1 for r in ans_rows if r["rag_cited"]) / len(ans_rows)
                if ans_rows
                else 0.0
            ),
            "refusal_acc": (
                sum(1 for r in unans_rows if r["rag_pass"]) / len(unans_rows)
                if unans_rows
                else 0.0
            ),
            "baseline_answerable_keyword_acc": (
                sum(r["baseline_kw_score"] for r in ans_rows) / len(ans_rows)
                if (compare_baseline and ans_rows)
                else None
            ),
            "citation_support_rate": (
                round(sum(r["citation_support_rate"] for r in ans_rows) / len(ans_rows), 4)
                if ans_rows
                else 1.0
            ),
            "error_breakdown": {
                "pass": sum(1 for r in qa_rows if r["error_type"] == "pass"),
                "retrieval_error": sum(1 for r in qa_rows if r["error_type"] == "retrieval_error"),
                "reasoning_error": sum(1 for r in qa_rows if r["error_type"] == "reasoning_error"),
                "hallucination": sum(1 for r in qa_rows if r["error_type"] == "hallucination"),
            },
        },
        "details": qa_rows,
    }

    out_path = (
        (cfg.logs_dir / "results_latest.json")
        if is_packaged_windows_app()
        else Path("eval/results_latest.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    console.print(
        f"\n[bold]Overall QA Pass Rate:[/bold] {summary['qa']['pass_rate']:.0%} "
        f"| Saved full report to [cyan]{out_path}[/cyan]"
    )
    return summary


def list_pillar_benchmarks(pillars_dir: Path | None = None) -> list[dict[str, Any]]:
    """List available 4-pillar public benchmark datasets under eval/pillars."""
    root = (
        Path(pillars_dir)
        if pillars_dir is not None
        else (resolve_bundled_eval_dir() / "pillars")
    )
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        items.append(
            {
                "pillar": data.get("pillar", path.stem),
                "name": data.get("name", path.stem),
                "description": data.get("description", ""),
                "doc_count": len(data.get("documents") or []),
                "question_count": len(data.get("questions") or []),
                "path": str(path),
            }
        )
    return items


def run_self_contained_eval(
    runtime: Any,
    eval_data: dict[str, Any],
    *,
    cfg: RagConfig | None = None,
    compare_baseline: bool = False,
    embedder: Any | None = None,
    reranker: Any | None = None,
    provider: Any | None = None,
) -> dict[str, Any]:
    """Run a self-contained dict benchmark (`documents` + `questions`) in an isolated temp store."""
    documents = eval_data.get("documents")
    questions = eval_data.get("questions")
    if not isinstance(documents, list) or not isinstance(questions, list) or not questions:
        raise ValueError("Self-contained eval dataset must include non-empty 'documents' and 'questions' lists.")

    base_cfg = cfg or runtime.load_config()
    eff_embedder = embedder or runtime.create_embedder(base_cfg)
    eff_reranker = reranker or runtime.get_reranker(base_cfg)
    eff_provider = provider or runtime.create_provider(base_cfg)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_root = Path(tmp)
        docs_dir = tmp_root / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        doc_paths: list[Path] = []
        for d in documents:
            if not isinstance(d, dict) or not d.get("filename"):
                continue
            fpath = docs_dir / Path(str(d["filename"])).name
            fpath.write_text(str(d.get("content") or ""), encoding="utf-8")
            doc_paths.append(fpath)

        iso_cfg = RagConfig(
            provider=base_cfg.provider,
            ollama_host=base_cfg.ollama_host,
            openai_base_url=base_cfg.openai_base_url,
            openai_api_key=base_cfg.openai_api_key,
            llm_model=base_cfg.llm_model,
            hf_models_dir=base_cfg.hf_models_dir,
            hf_n_gpu_layers=base_cfg.hf_n_gpu_layers,
            hf_token=base_cfg.hf_token,
            embed_provider=base_cfg.embed_provider,
            embed_model=base_cfg.embed_model,
            embed_device=base_cfg.embed_device,
            reranker_model=base_cfg.reranker_model,
            reranker_device=base_cfg.reranker_device,
            num_ctx=base_cfg.num_ctx,
            temperature=base_cfg.temperature,
            think=base_cfg.think,
            rag_mode=base_cfg.rag_mode,
            license_key=base_cfg.license_key,
            config_file=base_cfg.config_file,
            index_dir=tmp_root / "index",
            logs_dir=tmp_root / "logs",
        )
        iso_cfg.ensure_dirs()
        store = HybridStore(iso_cfg.index_dir / "workspaces" / "default")
        agent: RagAgent | None = None
        try:
            sync_paths(doc_paths, store, eff_embedder, iso_cfg)
            agent = RagAgent(iso_cfg, store, eff_embedder, eff_reranker, eff_provider)
            return run_evaluation(
                agent,
                compare_baseline=compare_baseline,
                questions_data=questions,
                quiet=True,
            )
        finally:
            store.close()
            agent = None
            gc.collect()


def run_four_pillar_benchmark(
    runtime: Any,
    *,
    pillars: list[str] | None = None,
    compare_baseline: bool = False,
    pillars_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all selected public benchmark pillars in isolated temporary workspaces."""
    available = list_pillar_benchmarks(pillars_dir=pillars_dir)
    if pillars:
        wanted = {p.strip().lower() for p in pillars if p.strip()}
        available = [item for item in available if str(item["pillar"]).lower() in wanted]
    if not available:
        raise ValueError("No matching pillar benchmark datasets found.")

    base_cfg = runtime.load_config()
    embedder = runtime.create_embedder(base_cfg)
    reranker = runtime.get_reranker(base_cfg)
    provider = runtime.create_provider(base_cfg)

    results: list[dict[str, Any]] = []
    agg_errors = {"pass": 0, "retrieval_error": 0, "reasoning_error": 0, "hallucination": 0}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_root = Path(tmp)
        for meta in available:
            data = json.loads(Path(meta["path"]).read_text(encoding="utf-8"))
            pid = str(meta["pillar"])
            docs_dir = tmp_root / pid / "docs"
            docs_dir.mkdir(parents=True, exist_ok=True)
            doc_paths: list[Path] = []
            for d in data.get("documents") or []:
                fpath = docs_dir / str(d["filename"])
                fpath.write_text(str(d["content"]), encoding="utf-8")
                doc_paths.append(fpath)

            p_cfg = RagConfig(
                provider=base_cfg.provider,
                ollama_host=base_cfg.ollama_host,
                openai_base_url=base_cfg.openai_base_url,
                openai_api_key=base_cfg.openai_api_key,
                llm_model=base_cfg.llm_model,
                hf_models_dir=base_cfg.hf_models_dir,
                hf_n_gpu_layers=base_cfg.hf_n_gpu_layers,
                hf_token=base_cfg.hf_token,
                embed_provider=base_cfg.embed_provider,
                embed_model=base_cfg.embed_model,
                embed_device=base_cfg.embed_device,
                reranker_model=base_cfg.reranker_model,
                reranker_device=base_cfg.reranker_device,
                num_ctx=base_cfg.num_ctx,
                temperature=base_cfg.temperature,
                think=base_cfg.think,
                rag_mode=base_cfg.rag_mode,
                license_key=base_cfg.license_key,
                config_file=base_cfg.config_file,
                index_dir=tmp_root / pid / "index",
                logs_dir=tmp_root / pid / "logs",
            )
            p_cfg.ensure_dirs()
            store = HybridStore(p_cfg.index_dir / "workspaces" / "default")
            agent: RagAgent | None = None
            try:
                sync_paths(doc_paths, store, embedder, p_cfg)
                agent = RagAgent(p_cfg, store, embedder, reranker, provider)
                summary = run_evaluation(
                    agent,
                    compare_baseline=compare_baseline,
                    questions_data=data.get("questions") or [],
                    quiet=True,
                )
            finally:
                store.close()
                agent = None
                gc.collect()

            eb = summary["qa"]["error_breakdown"]
            for k in agg_errors:
                agg_errors[k] += int(eb.get(k, 0))
            results.append(
                {
                    "pillar": pid,
                    "name": meta["name"],
                    "retrieval": summary["retrieval"],
                    "qa": summary["qa"],
                }
            )

    avg_pass = sum(r["qa"]["pass_rate"] for r in results) / len(results)
    avg_recall = sum(r["retrieval"]["reranked_recall_at_5"] for r in results) / len(results)
    md_lines = [
        "| Pillar | Rerank Recall@5 | QA Pass Rate | Cited | CiteFix Support | Ret Err | Reas Err | Halluc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        eb = r["qa"]["error_breakdown"]
        md_lines.append(
            f"| {r['name']} | {r['retrieval']['reranked_recall_at_5']:.0%} | "
            f"{r['qa']['pass_rate']:.0%} | {r['qa']['citation_rate']:.0%} | "
            f"{r['qa']['citation_support_rate']:.0%} | {eb['retrieval_error']} | "
            f"{eb['reasoning_error']} | {eb['hallucination']} |"
        )
    return {
        "model": base_cfg.llm_model,
        "pillars": results,
        "overall": {
            "pillar_count": len(results),
            "avg_reranked_recall_at_5": round(avg_recall, 4),
            "avg_pass_rate": round(avg_pass, 4),
            "error_breakdown": agg_errors,
        },
        "markdown_table": "\n".join(md_lines),
    }
