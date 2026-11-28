"""Step 5 evaluation harness: retrieval benchmark + baseline vs. Agentic RAG."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from rag_agent.agent import RagAgent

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
        questions = questions_data
    elif eval_file is not None:
        questions = json.loads(eval_file.read_text(encoding="utf-8"))
    else:
        raise ValueError("Either eval_file or questions_data must be provided.")
    cfg = agent.config

    retrieval_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []

    for item in questions:
        qid = item["id"]
        question = item["question"]
        expected_sources = item.get("expected_sources", [])
        expected_keywords = item.get("expected_keywords", [])
        unanswerable = bool(item.get("unanswerable", False))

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
        if unanswerable:
            rag_pass = _is_refusal(rag_res.answer)
            rag_kw = 1.0 if rag_pass else 0.0
            rag_cited = True
        else:
            rag_kw = _keyword_coverage(rag_res.answer, expected_keywords)
            rag_cited = _has_citation(rag_res.answer, expected_sources)
            rag_pass = rag_kw >= 0.75 and rag_cited

        qa_rows.append(
            {
                "id": qid,
                "question": question,
                "unanswerable": unanswerable,
                "rag_pass": rag_pass,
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
        },
        "details": qa_rows,
    }

    out_path = Path("eval/results_latest.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    console.print(
        f"\n[bold]Overall QA Pass Rate:[/bold] {summary['qa']['pass_rate']:.0%} "
        f"| Saved full report to [cyan]{out_path}[/cyan]"
    )
    return summary
