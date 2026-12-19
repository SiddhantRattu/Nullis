"""Deep Research planner and CaMeL-isolated Web+Local streaming executor."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from rag_agent.agent import (
    _EMOJI_STRIP_RE,
    _collect_allowed_urls,
    _contextualize_followup_query,
    _format_chunks_for_tool,
    _normalize_chart_blocks_in_answer,
    _pack_history_for_context,
    _progress_step,
    _strip_ungrounded_urls,
    _user_requested_emojis,
    AgentResult,
    RagAgent,
    serialize_sources,
    strip_decorative_emojis,
)
from rag_agent.duckdb_tool import execute_table_query, list_workspace_tables
from rag_agent.store import EmbeddingMismatchError
from rag_agent.tools_extra import enrich_web_results, search_research_web, search_web

_DEFAULT_SEARCH_WEB = search_web

_ACTIVE_RUNS_LOCK = threading.Lock()
_ACTIVE_RUNS: dict[str, threading.Event] = {}

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_FRESHNESS_QUERY_RE = re.compile(
    r"\b(latest|recent|current|currently|today|202[5-9]|2030|price|pricing|cost|release|released|version|update|news|now|benchmark|benchmarks)\b",
    re.IGNORECASE,
)
_RERANK_WEB_LOCK = threading.Lock()


def register_research_run(run_id: str) -> threading.Event:
    """Register a cancel event for an active research run."""
    clean_id = (run_id or "").strip() or uuid.uuid4().hex[:12]
    ev = threading.Event()
    with _ACTIVE_RUNS_LOCK:
        _ACTIVE_RUNS[clean_id] = ev
    return ev


def cancel_research_run(run_id: str) -> bool:
    """Signal immediate cancellation for an active research run."""
    clean_id = (run_id or "").strip()
    if not clean_id:
        return False
    with _ACTIVE_RUNS_LOCK:
        ev = _ACTIVE_RUNS.get(clean_id)
        if ev is None:
            return False
        ev.set()
        return True


def clear_research_run(run_id: str) -> None:
    """Remove a completed or stopped research run from the active registry."""
    clean_id = (run_id or "").strip()
    if not clean_id:
        return
    with _ACTIVE_RUNS_LOCK:
        _ACTIVE_RUNS.pop(clean_id, None)


@dataclass
class ResearchSubQuestion:
    """Single editable step in a Deep Research plan."""

    id: str
    question: str
    source_type: str = "web"  # "web" | "local" | "data"
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "source_type": self.source_type,
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any], index: int = 1) -> "ResearchSubQuestion":
        q = str(raw.get("question") or "").strip()
        stype = str(raw.get("source_type") or "web").strip().lower()
        if stype not in {"web", "local", "data"}:
            stype = "web"
        sid = str(raw.get("id") or f"sq_{index}").strip() or f"sq_{index}"
        enabled = bool(raw.get("enabled", True))
        return cls(id=sid, question=q, source_type=stype, enabled=enabled)


@dataclass
class ResearchPlan:
    """Editable multi-step plan approved by the user before Deep Research runs."""

    plan_id: str
    topic: str
    objective: str
    output_format: str = "Structured Report"
    depth: str = "standard"
    uses_web: bool = True
    uses_local_docs: bool = False
    attached_names: list[str] = field(default_factory=list)
    sub_questions: list[ResearchSubQuestion] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "topic": self.topic,
            "objective": self.objective,
            "output_format": self.output_format,
            "depth": self.depth,
            "uses_web": bool(self.uses_web),
            "uses_local_docs": bool(self.uses_local_docs),
            "attached_names": list(self.attached_names),
            "sub_questions": [sq.to_dict() for sq in self.sub_questions],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, fallback_topic: str = "") -> "ResearchPlan":
        depth = str(raw.get("depth") or "standard").strip().lower()
        if depth not in {"standard", "deep"}:
            depth = "standard"
        topic = str(raw.get("topic") or fallback_topic or "").strip()
        objective = str(raw.get("objective") or f"Research and synthesize findings on: {topic}").strip()
        output_format = str(raw.get("output_format") or "Structured Report").strip()
        uses_web = bool(raw.get("uses_web", True))
        uses_local = bool(raw.get("uses_local_docs", False))
        att_names = [str(n).strip() for n in (raw.get("attached_names") or []) if str(n).strip()]
        sqs: list[ResearchSubQuestion] = []
        for idx, item in enumerate(raw.get("sub_questions") or [], start=1):
            if not isinstance(item, dict):
                continue
            sq = ResearchSubQuestion.from_dict(item, index=idx)
            if not sq.question:
                continue
            if not uses_web and sq.source_type == "web":
                sq.source_type = "local"
            if not uses_local and not att_names and sq.source_type in {"local", "data"}:
                sq.source_type = "web" if uses_web else "local"
            sqs.append(sq)
        if not sqs and topic:
            sqs = _build_fallback_subquestions(
                topic=topic,
                depth=depth,
                uses_web=uses_web,
                uses_local=uses_local or bool(att_names),
                has_tables=False,
            )
        return cls(
            plan_id=str(raw.get("plan_id") or uuid.uuid4().hex[:10]),
            topic=topic,
            objective=objective,
            output_format=output_format,
            depth=depth,
            uses_web=uses_web,
            uses_local_docs=uses_local,
            attached_names=att_names,
            sub_questions=sqs,
        )


def _normalize_source_type(
    raw_type: str,
    *,
    uses_web: bool,
    uses_local: bool,
    has_tables: bool,
) -> str:
    st = (raw_type or "web").strip().lower()
    if st not in {"web", "local", "data"}:
        st = "web" if uses_web else "local"
    if not uses_web and st == "web":
        return "data" if (has_tables and not uses_local) else "local"
    if not uses_local and st in {"local", "data"}:
        return "web" if uses_web else "local"
    if st == "data" and not has_tables:
        return "local" if uses_local else ("web" if uses_web else "local")
    return st


def _build_fallback_subquestions(
    *,
    topic: str,
    depth: str,
    uses_web: bool,
    uses_local: bool,
    has_tables: bool,
) -> list[ResearchSubQuestion]:
    clean_topic = " ".join((topic or "").split()).strip()
    target = 6 if depth == "deep" else 4
    candidates: list[tuple[str, str]] = []
    if uses_web:
        candidates.extend(
            [
                (f"{clean_topic} overview key facts specifications and background", "web"),
                (f"{clean_topic} latest updates releases benchmarks or pricing", "web"),
                (f"{clean_topic} pros cons limitations and independent reviews", "web"),
            ]
        )
    if uses_local:
        candidates.extend(
            [
                (f"{clean_topic} relevant clauses figures and evidence in workspace or attached files", "local"),
                (f"{clean_topic} gaps risks or discrepancies across local documents", "local"),
            ]
        )
    if has_tables:
        candidates.append((f"{clean_topic} key quantitative metrics from workspace tables", "data"))
    if uses_web and depth == "deep":
        candidates.extend(
            [
                (f"{clean_topic} alternatives and side by side comparison", "web"),
                (f"{clean_topic} practical recommendations and outlook", "web"),
            ]
        )
    if not candidates:
        candidates = [(clean_topic, "local")]

    out: list[ResearchSubQuestion] = []
    for idx, (q_text, stype) in enumerate(candidates[:target], start=1):
        norm_st = _normalize_source_type(
            stype, uses_web=uses_web, uses_local=uses_local, has_tables=has_tables
        )
        out.append(ResearchSubQuestion(id=f"sq_{idx}", question=q_text, source_type=norm_st, enabled=True))
    return out


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = str(raw_text or "").strip()
    if not text:
        return None
    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


def generate_research_plan(
    agent: RagAgent,
    question: str,
    *,
    history: list[dict[str, str]] | None = None,
    depth: str = "standard",
    uses_web: bool = True,
    doc_names: list[str] | None = None,
    attached_names: list[str] | None = None,
    has_tables: bool = False,
    cancel_event: threading.Event | None = None,
) -> ResearchPlan:
    """Draft an editable Deep Research plan using only topic, chat context, and file names."""
    clean_depth = "deep" if str(depth or "").strip().lower() == "deep" else "standard"
    contextual_topic = _contextualize_followup_query(question, history) or str(question or "").strip()
    att_list = [str(n).strip() for n in (attached_names or []) if str(n).strip()]
    doc_list = [str(n).strip() for n in (doc_names or []) if str(n).strip()]
    local_available = bool(doc_list or att_list or has_tables)
    effective_web = bool(uses_web and agent.config.enable_web_search)

    if cancel_event is not None and cancel_event.is_set():
        return ResearchPlan(
            plan_id=uuid.uuid4().hex[:10],
            topic=contextual_topic,
            objective=f"Investigate: {contextual_topic}",
            output_format="Structured Report",
            depth=clean_depth,
            uses_web=effective_web,
            uses_local_docs=local_available,
            attached_names=att_list,
            sub_questions=[],
        )

    sub_count = "6 to 7" if clean_depth == "deep" else "3 to 5"
    allowed_sources: list[str] = []
    if effective_web:
        allowed_sources.append("web")
    if local_available:
        allowed_sources.append("local")
    if has_tables:
        allowed_sources.append("data")
    if not allowed_sources:
        allowed_sources = ["local"]

    # CaMeL isolation: local planner may see workspace/attached titles only (never document text),
    # and omits prior chat history when web research is enabled so past doc excerpts cannot bleed into web queries.
    scope_desc = (
        f"Available sources: {', '.join(allowed_sources)}. "
        f"Workspace/attached file names (titles only, NEVER copy private filenames into web sub-questions): "
        f"{', '.join((att_list + doc_list)[:12]) or 'none'}."
    )
    if effective_web:
        plan_history: list[dict[str, Any]] = []
    else:
        plan_history = _pack_history_for_context(history, num_ctx=min(agent.config.num_ctx, 8192))[-4:]
    sys_msg = (
        "You are a precision Research Planner inside Nullis. Break the user's request into a clear, non-overlapping research plan. "
        "Return ONLY valid JSON matching this schema:\n"
        '{"objective": "1-sentence research goal", "output_format": "Structured Report | Comparison Matrix | Executive Brief | Action Plan", '
        '"sub_questions": [{"question": "focused searchable question", "source_type": "web|local|data"}]}\n'
        f"Produce {sub_count} crisp sub-questions. Only use allowed source_type values: {', '.join(allowed_sources)}. "
        "Make web sub-questions keyword-rich and self-contained (never use pronouns like 'it' or 'they'). Do not use emojis."
    )
    msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_msg}]
    msgs.extend(plan_history)
    msgs.append(
        {
            "role": "user",
            "content": f"Research request: {contextual_topic}\n{scope_desc}\nDepth: {clean_depth}",
        }
    )

    objective = f"Investigate and synthesize verified findings on: {contextual_topic}"
    output_format = "Structured Report"
    sub_questions: list[ResearchSubQuestion] = []

    try:
        if cancel_event is None or not cancel_event.is_set():
            prepared_plan_msgs = agent._prepare_llm_messages(msgs, purpose="research_plan")
            resp = agent.provider.chat(
                agent.config.llm_model,
                prepared_plan_msgs,
                tools=None,
                temperature=min(0.3, float(agent.config.temperature)),
                num_ctx=agent.config.num_ctx,
                think=False,
            )
            parsed = _extract_json_object(getattr(resp, "content", ""))
            if parsed:
                if str(parsed.get("objective") or "").strip():
                    objective = strip_decorative_emojis(str(parsed["objective"]).strip())
                if str(parsed.get("output_format") or "").strip():
                    output_format = strip_decorative_emojis(str(parsed["output_format"]).strip())
                raw_sqs = parsed.get("sub_questions") or []
                max_n = 8 if clean_depth == "deep" else 5
                for idx, item in enumerate(raw_sqs[:max_n], start=1):
                    if isinstance(item, dict):
                        q_text = strip_decorative_emojis(str(item.get("question") or "").strip())
                        raw_st = str(item.get("source_type") or allowed_sources[0])
                    elif isinstance(item, str):
                        q_text = strip_decorative_emojis(item.strip())
                        raw_st = allowed_sources[0]
                    else:
                        continue
                    if not q_text:
                        continue
                    norm_st = _normalize_source_type(
                        raw_st,
                        uses_web=effective_web,
                        uses_local=local_available,
                        has_tables=has_tables,
                    )
                    sub_questions.append(
                        ResearchSubQuestion(
                            id=f"sq_{len(sub_questions) + 1}",
                            question=q_text,
                            source_type=norm_st,
                            enabled=True,
                        )
                    )
    except Exception:
        sub_questions = []

    if not sub_questions:
        sub_questions = _build_fallback_subquestions(
            topic=contextual_topic,
            depth=clean_depth,
            uses_web=effective_web,
            uses_local=local_available,
            has_tables=has_tables,
        )

    return ResearchPlan(
        plan_id=uuid.uuid4().hex[:10],
        topic=contextual_topic,
        objective=objective,
        output_format=output_format,
        depth=clean_depth,
        uses_web=effective_web,
        uses_local_docs=local_available,
        attached_names=att_list,
        sub_questions=sub_questions,
    )


def _freshness_adjustment(
    published_at: str,
    *,
    query_wants_fresh: bool,
    today: date | None = None,
) -> float:
    """Compute small freshness tie-breaker / decay adjustment for time-sensitive web queries."""
    if not published_at or not query_wants_fresh:
        return 0.0
    try:
        pub_date = date.fromisoformat(str(published_at).strip()[:10])
    except ValueError:
        return 0.0
    ref_today = today or date.today()
    age_days = (ref_today - pub_date).days
    if age_days <= 180:
        return 0.06
    if age_days <= 365:
        return 0.02
    if age_days > 1095:
        return -0.08
    if age_days > 730:
        return -0.04
    return 0.0


def rerank_web_hits(
    agent: RagAgent,
    query: str,
    hits: list[dict[str, Any]],
    *,
    top_k: int = 4,
    today: date | None = None,
) -> list[dict[str, Any]]:
    """Score and reorder web search hits using Nullis's local ONNX reranker + freshness."""
    if not hits:
        return []
    reranker = getattr(agent, "reranker", None)
    if len(hits) == 1 or reranker is None:
        return [dict(h) for h in hits[:top_k]]

    candidates: list[dict[str, Any]] = []
    for idx, h in enumerate(hits):
        title = str(h.get("title") or h.get("domain") or "").strip()
        domain = str(h.get("domain") or "").strip()
        pub = str(h.get("published_at") or "").strip()
        body = str(h.get("excerpt") or h.get("snippet") or "").strip()
        ctx_text = f"{title} ({domain}) {pub}: {body}".strip()[:1500]
        candidates.append({"_idx": idx, "contextual_text": ctx_text})

    try:
        with _RERANK_WEB_LOCK:
            scored_cands = reranker.rerank(query, candidates, top_k=len(candidates))
    except Exception:
        return [dict(h) for h in hits[:top_k]]

    scores_by_idx: dict[int, float] = {}
    for item in scored_cands or []:
        if not isinstance(item, dict) or "_idx" not in item:
            continue
        try:
            scores_by_idx[int(item["_idx"])] = float(item.get("rerank_score", 0.0))
        except (TypeError, ValueError):
            pass

    if not scores_by_idx:
        return [dict(h) for h in hits[:top_k]]

    query_wants_fresh = bool(_FRESHNESS_QUERY_RE.search(query or ""))
    ranked: list[tuple[float, float, int, dict[str, Any]]] = []
    for orig_idx, raw_hit in enumerate(hits):
        item = dict(raw_hit)
        base_score = scores_by_idx.get(orig_idx, 0.0)
        item["rerank_score"] = round(base_score, 4)
        adj = _freshness_adjustment(
            str(item.get("published_at") or ""),
            query_wants_fresh=query_wants_fresh,
            today=today,
        )
        ranked.append((base_score + adj, base_score, -orig_idx, item))

    ranked.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    return [row[3] for row in ranked[:top_k]]


def _compress_web_finding(sub: ResearchSubQuestion, hits: list[dict[str, Any]]) -> str:
    if not hits:
        return f"Sub-question: {sub.question}\nFindings: No web results found."
    lines = [f"Sub-question [{sub.id} | web]: {sub.question}"]
    for h in hits[:4]:
        title = str(h.get("title") or h.get("domain") or "Web Source").strip()
        url = str(h.get("url") or "").strip()
        pub = str(h.get("published_at") or "").strip()
        rscore = h.get("rerank_score")
        meta_tags: list[str] = []
        if pub:
            meta_tags.append(pub)
        if rscore is not None:
            try:
                meta_tags.append(f"score: {float(rscore):.2f}")
            except (TypeError, ValueError):
                pass
        meta_prefix = f"[{' · '.join(meta_tags)}] " if meta_tags else ""
        snip = str(h.get("snippet") or "").strip()
        exc = str(h.get("excerpt") or "").strip()
        exc_limit = 1300 if "| --- |" in exc else 1000
        body = exc[:exc_limit] if exc else snip[:450]
        if exc and snip and snip[:60].lower() not in exc.lower():
            body = f"{snip[:240]} | {exc[:900]}"
        lines.append(f"- {meta_prefix}[{title}]({url}):\n{body}" if "\n" in body else f"- {meta_prefix}[{title}]({url}): {body}")
    return "\n".join(lines)[:2600]


def generate_research_followups(
    question: str,
    plan: ResearchPlan,
    findings: list[dict[str, Any]],
    *,
    has_both_tracks: bool = False,
) -> list[dict[str, Any]]:
    """Generate targeted post-report drill-down actions that reuse gathered research evidence."""
    followups: list[dict[str, Any]] = []
    if has_both_tracks:
        followups.append(
            {
                "label": "Audit file vs. web risks",
                "prompt": (
                    "Focus strictly on contradictions, outdated figures, and risk action items "
                    "between my local files and the live web evidence."
                ),
                "reuse_evidence": True,
            }
        )
    else:
        followups.append(
            {
                "label": "1-page executive brief",
                "prompt": (
                    "Condense these research findings into a sharp 1-page executive brief with "
                    "key numbers, verdict, and recommended next steps."
                ),
                "reuse_evidence": True,
            }
        )
    followups.append(
        {
            "label": "Compare options in a chart",
            "prompt": (
                "Create a side-by-side comparison table and a visual ```chart JSON block "
                "using only verified numbers from the gathered evidence."
            ),
            "reuse_evidence": True,
        }
    )
    followups.append(
        {
            "label": "Dig into gaps & trade-offs",
            "prompt": (
                "Identify the biggest unanswered questions, caveats, and key trade-offs from "
                "these findings and recommend what to verify next."
            ),
            "reuse_evidence": True,
        }
    )
    return followups


def _compress_local_finding(
    sub: ResearchSubQuestion,
    chunks: list[dict[str, Any]],
    *,
    table_summary: str = "",
) -> str:
    lines = [f"Sub-question [{sub.id} | {sub.source_type}]: {sub.question}"]
    if table_summary:
        lines.append(table_summary[:900])
    if chunks:
        lines.append(_format_chunks_for_tool(chunks[:4], include_score=True)[:1400])
    elif not table_summary:
        lines.append("Findings: No matching workspace passages found for this sub-question.")
    return "\n".join(lines)[:2000]


def _plan_reflection_queries(
    agent: RagAgent,
    topic: str,
    web_findings: list[dict[str, Any]],
    *,
    max_queries: int = 2,
) -> list[str]:
    """Identify evidence gaps from Phase A web findings only (never private docs) for follow-up search."""
    existing_qs = {str(f.get("question") or "").strip().lower() for f in web_findings}
    thin_sqs = [
        str(f.get("question") or "").strip()
        for f in web_findings
        if int(f.get("count") or 0) < 2 and str(f.get("question") or "").strip()
    ]
    web_digest = "\n\n".join(
        str(f.get("summary_text") or "").strip()[:900]
        for f in web_findings
        if str(f.get("summary_text") or "").strip()
    )[:5000]

    candidates: list[str] = []
    try:
        sys_msg = (
            "You audit initial web research findings for missing concrete facts, pricing, dates, benchmarks, or contradictions. "
            "Return ONLY valid JSON: {\"follow_up_queries\": [\"short specific search query\", ...]}. "
            f"Provide at most {max_queries} focused, keyword-rich follow-up queries that do NOT repeat existing sub-questions. No emojis."
        )
        user_msg = (
            f"Topic: {topic}\n"
            f"Thin/0-hit sub-questions: {thin_sqs or 'none'}\n\n"
            f"Initial web findings:\n{web_digest or '(empty)'}"
        )
        prepared_refl_msgs = agent._prepare_llm_messages(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            purpose="research_reflection",
        )
        resp = agent.provider.chat(
            agent.config.llm_model,
            prepared_refl_msgs,
            tools=None,
            temperature=min(0.2, float(agent.config.temperature)),
            num_ctx=agent.config.num_ctx,
            think=False,
        )
        parsed = _extract_json_object(getattr(resp, "content", ""))
        if parsed and isinstance(parsed.get("follow_up_queries"), list):
            for raw_q in parsed["follow_up_queries"]:
                q = strip_decorative_emojis(str(raw_q or "").strip())
                if q and q.lower() not in existing_qs and q.lower() not in {c.lower() for c in candidates}:
                    candidates.append(q[:140])
                if len(candidates) >= max_queries:
                    break
    except Exception:
        candidates = []

    if not candidates:
        for tq in thin_sqs:
            refined = f"{tq} benchmarks pricing specifications limitations"[:140].strip()
            if refined.lower() not in existing_qs:
                candidates.append(refined)
            if len(candidates) >= max_queries:
                break
        if not candidates and topic.strip():
            fallback_q = f"{topic.strip()} independent reviews benchmarks latest updates"[:140].strip()
            if fallback_q.lower() not in existing_qs:
                candidates.append(fallback_q)

    return candidates[:max_queries]


def _stream_close(gen: Any) -> None:
    close_fn = getattr(gen, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _gather_single_web_step(
    agent: RagAgent,
    query_text: str,
    *,
    max_results: int = 6,
    enrich_chars: int = 1800,
    top_k: int = 4,
    cancel_event: threading.Event | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Run web search -> table/date-aware enrichment -> local ONNX reranking for one query."""
    t_sq = time.perf_counter()
    if cancel_event is not None and cancel_event.is_set():
        return [], 0.0

    used_default = search_web is _DEFAULT_SEARCH_WEB
    try:
        if used_default:
            hits: list[dict[str, Any]] = list(search_research_web(query_text, max_results=max_results))
        else:
            hits = list(search_web(query_text, max_results=max_results))
    except Exception:
        hits = []

    if cancel_event is not None and cancel_event.is_set():
        return [], (time.perf_counter() - t_sq) * 1000.0

    if hits and used_default:
        try:
            hits = enrich_web_results(hits, max_pages=3, max_chars=enrich_chars)
        except Exception:
            pass

    if cancel_event is not None and cancel_event.is_set():
        return [], (time.perf_counter() - t_sq) * 1000.0

    if len(hits) > 1:
        hits = rerank_web_hits(agent, query_text, hits, top_k=top_k)

    return hits[:top_k], (time.perf_counter() - t_sq) * 1000.0


def run_research_stream(
    agent: RagAgent,
    question: str,
    plan: ResearchPlan,
    *,
    history: list[dict[str, str]] | None = None,
    attachment_context: str = "",
    images: list[str] | None = None,
    doc_ids: list[str] | None = None,
    cancel_event: threading.Event | None = None,
    run_id: str = "",
    prefilled_findings: list[dict[str, Any]] | None = None,
    custom_instruction: str = "",
    max_web_workers: int = 3,
) -> Iterator[dict[str, Any]]:
    """Execute an approved ResearchPlan in privacy-isolated phases with instant cancellation."""
    t0 = time.perf_counter()
    active_run_id = run_id or uuid.uuid4().hex[:12]
    cevent = cancel_event or threading.Event()
    allow_emoji = _user_requested_emojis(question)

    def _cancelled() -> bool:
        return cevent.is_set()

    yield {"type": "mode", "mode": "research"}
    yield {"type": "run_started", "run_id": active_run_id, "plan": plan.to_dict()}

    steps: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = [dict(f) for f in (prefilled_findings or []) if isinstance(f, dict)]
    collected_chunks: list[dict[str, Any]] = []
    seen_chunk_keys: set[tuple[str, int]] = set()
    web_sources: list[dict[str, str]] = []
    seen_web_urls: set[str] = set()

    def _add_web_hits(hits: list[dict[str, str]]) -> None:
        for h in hits:
            u = str(h.get("url") or "").strip()
            if not u or u in seen_web_urls:
                continue
            seen_web_urls.add(u)
            web_sources.append(dict(h))

    def _add_chunks(chunks: list[dict[str, Any]]) -> None:
        for c in chunks:
            key = (str(c.get("doc_id") or ""), int(c.get("chunk_index", 0)))
            if key in seen_chunk_keys or not key[0]:
                continue
            seen_chunk_keys.add(key)
            collected_chunks.append(c)

    if findings:
        rebuilt: list[dict[str, Any]] = []
        for idx, raw_f in enumerate(findings, start=1):
            f = dict(raw_f)
            w_hits = [dict(h) for h in (f.get("web_hits") or []) if isinstance(h, dict)]
            d_hits = [dict(c) for c in (f.get("doc_hits") or []) if isinstance(c, dict)]
            st = str(f.get("source_type") or "web").strip().lower()
            sq_obj = ResearchSubQuestion(
                id=str(f.get("sub_id") or f"sq_{idx}"),
                question=str(f.get("question") or question),
                source_type="web" if st in {"web", "reflection"} else st,
                enabled=True,
            )
            if f.get("recompress"):
                if st in {"web", "reflection"}:
                    f["summary_text"] = _compress_web_finding(sq_obj, w_hits) if w_hits else ""
                    f["count"] = len(w_hits)
                else:
                    f["summary_text"] = _compress_local_finding(sq_obj, d_hits) if d_hits else ""
                    f["count"] = len(d_hits)
                f.pop("recompress", None)
            _add_web_hits(w_hits)
            _add_chunks(d_hits)
            if w_hits or d_hits or str(f.get("summary_text") or "").strip():
                rebuilt.append(f)
        findings = rebuilt
    else:
        enabled_sqs = [sq for sq in plan.sub_questions if sq.enabled and sq.question.strip()]
        # CaMeL strict two-phase isolation: ALL Web Track queries execute first using ONLY plan/public text,
        # strictly BEFORE any local document/attachment/table content enters context.
        web_sqs = [sq for sq in enabled_sqs if sq.source_type == "web"] if (plan.uses_web and agent.config.enable_web_search) else []
        local_sqs = [sq for sq in enabled_sqs if sq.source_type in {"local", "data"}]

        if web_sqs and agent.store.total_chunks() == 0 and not (attachment_context or "").strip():
            pass

        def _make_stopped(ans: str = "", think: str = "") -> dict[str, Any]:
            return {
                "type": "stopped",
                "run_id": active_run_id,
                "answer": ans,
                "thinking": think,
                "findings": findings,
                "sources": serialize_sources(collected_chunks),
                "web_sources": web_sources,
                "progress_steps": steps,
                "latency_s": round(time.perf_counter() - t0, 3),
            }

        def _run_web_batch(
            batch_items: list[tuple[ResearchSubQuestion, str, str, str, int, int]],
        ) -> Iterator[dict[str, Any]]:
            if not batch_items:
                return False
            use_parallel = (
                len(batch_items) > 1
                and max_web_workers > 1
                and (search_web is _DEFAULT_SEARCH_WEB)
            )
            if not use_parallel:
                for b_idx, (sq_item, f_type, lbl_prefix, step_prefix, max_res, enr_chars) in enumerate(batch_items, start=1):
                    if _cancelled():
                        yield _make_stopped()
                        return True
                    yield {
                        "type": "status",
                        "stage": "searching",
                        "text": f"{lbl_prefix} ({b_idx}/{len(batch_items)}): {sq_item.question}",
                    }
                    hits, ms_elapsed = _gather_single_web_step(
                        agent,
                        sq_item.question,
                        max_results=max_res,
                        enrich_chars=enr_chars,
                        top_k=4,
                        cancel_event=cevent,
                    )
                    if _cancelled():
                        yield _make_stopped()
                        return True
                    _add_web_hits(hits)
                    step_obj = _progress_step(
                        f"{step_prefix}_{sq_item.id}",
                        f"{'Gap check' if f_type == 'reflection' else 'Web'}: {sq_item.question[:64]}",
                        ms=ms_elapsed,
                        count=len(hits),
                    )
                    steps.append(step_obj)
                    finding_obj = {
                        "sub_id": sq_item.id,
                        "question": sq_item.question,
                        "source_type": f_type,
                        "summary_text": _compress_web_finding(sq_item, hits),
                        "web_hits": hits,
                        "doc_hits": [],
                        "count": len(hits),
                    }
                    findings.append(finding_obj)
                    yield {
                        "type": "status",
                        "stage": "searching",
                        "text": step_obj["label"],
                        "step": step_obj,
                    }
                    yield {"type": "finding", "finding": finding_obj}
                return False

            if _cancelled():
                yield _make_stopped()
                return True
            first_lbl = batch_items[0][2]
            yield {
                "type": "status",
                "stage": "searching",
                "text": f"{first_lbl}: gathering {len(batch_items)} queries in parallel...",
            }
            ordered_records: list[tuple[int, dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []

            def _flush_ordered_records() -> None:
                if not ordered_records:
                    return
                ordered_records.sort(key=lambda r: r[0])
                for _pos, step_obj, finding_obj, h_list in ordered_records:
                    steps.append(step_obj)
                    findings.append(finding_obj)
                    _add_web_hits(h_list)
                ordered_records.clear()

            pool = ThreadPoolExecutor(max_workers=min(int(max_web_workers), len(batch_items)))
            cancelled_mid_batch = False
            fut_map: dict[Any, Any] = {}
            try:
                fut_map = {
                    pool.submit(
                        _gather_single_web_step,
                        agent,
                        sq_item.question,
                        max_results=max_res,
                        enrich_chars=enr_chars,
                        top_k=4,
                        cancel_event=cevent,
                    ): (pos, sq_item, f_type, step_prefix)
                    for pos, (sq_item, f_type, _lbl, step_prefix, max_res, enr_chars) in enumerate(batch_items)
                }
                pending = set(fut_map.keys())
                while pending:
                    if _cancelled():
                        cancelled_mid_batch = True
                        break
                    done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                    if _cancelled():
                        cancelled_mid_batch = True
                        break
                    for fut in done:
                        pos, sq_item, f_type, step_prefix = fut_map[fut]
                        try:
                            hits, ms_elapsed = fut.result()
                        except Exception:
                            hits, ms_elapsed = [], 0.0
                        if _cancelled():
                            cancelled_mid_batch = True
                            break
                        step_obj = _progress_step(
                            f"{step_prefix}_{sq_item.id}",
                            f"{'Gap check' if f_type == 'reflection' else 'Web'}: {sq_item.question[:64]}",
                            ms=ms_elapsed,
                            count=len(hits),
                        )
                        finding_obj = {
                            "sub_id": sq_item.id,
                            "question": sq_item.question,
                            "source_type": f_type,
                            "summary_text": _compress_web_finding(sq_item, hits),
                            "web_hits": hits,
                            "doc_hits": [],
                            "count": len(hits),
                        }
                        ordered_records.append((pos, step_obj, finding_obj, hits))
                        yield {
                            "type": "status",
                            "stage": "searching",
                            "text": step_obj["label"],
                            "step": step_obj,
                        }
                        yield {"type": "finding", "finding": finding_obj}
                    if cancelled_mid_batch:
                        break
                if cancelled_mid_batch:
                    _flush_ordered_records()
                    for other in fut_map:
                        if not other.done():
                            other.cancel()
                    yield _make_stopped()
                    return True
            finally:
                has_unfinished = any(not f.done() for f in fut_map)
                if cancelled_mid_batch or has_unfinished:
                    cevent.set()
                    pool.shutdown(wait=False, cancel_futures=True)
                else:
                    pool.shutdown(wait=True, cancel_futures=False)

            _flush_ordered_records()
            return False

        web_batch = [
            (sq, "web", "Web research", "research_web", 6, 1800)
            for sq in web_sqs
        ]
        if (yield from _run_web_batch(web_batch)):
            return

        # Phase A.5 — Deep Reflection Gap-Check (deep mode only, STRICTLY before Phase B local docs for CaMeL isolation)
        if plan.depth == "deep" and web_sqs and not _cancelled():
            yield {
                "type": "status",
                "stage": "searching",
                "text": "Checking research gaps...",
            }
            gap_queries = _plan_reflection_queries(
                agent,
                question,
                [f for f in findings if f.get("source_type") == "web"],
                max_queries=2,
            )
            gap_batch = [
                (
                    ResearchSubQuestion(id=f"gap_{g_idx}", question=gap_q, source_type="web", enabled=True),
                    "reflection",
                    "Gap check",
                    "research_gap",
                    4,
                    1600,
                )
                for g_idx, gap_q in enumerate(gap_queries, start=1)
            ]
            if (yield from _run_web_batch(gap_batch)):
                return

        # Phase B — Local Documents & Spreadsheets (100% Offline, after all outbound web queries complete)
        has_indexed = agent.store.total_chunks() > 0
        empty_scope = doc_ids is not None and not any(str(d).strip() for d in doc_ids)
        if local_sqs and has_indexed and not empty_scope:
            all_tables = list_workspace_tables(agent.store)
            if doc_ids is not None:
                allowed_ids = {str(d).strip() for d in doc_ids if str(d).strip()}
                allowed_paths = {
                    str(d.get("path") or d.get("filepath") or "")
                    for d in agent.store.list_documents()
                    if str(d.get("doc_id") or "") in allowed_ids
                }
                tables = [t for t in all_tables if str(t.get("filepath") or "") in allowed_paths]
            else:
                tables = all_tables
        else:
            tables = []

        for idx, sq in enumerate(local_sqs, start=1):
            if _cancelled():
                yield {
                    "type": "stopped",
                    "run_id": active_run_id,
                    "answer": "",
                    "thinking": "",
                    "findings": findings,
                    "sources": serialize_sources(collected_chunks),
                    "web_sources": web_sources,
                    "progress_steps": steps,
                    "latency_s": round(time.perf_counter() - t0, 3),
                }
                return

            yield {
                "type": "status",
                "stage": "reranking",
                "text": f"Local research ({idx}/{len(local_sqs)}): {sq.question}",
            }
            t_loc = time.perf_counter()
            chunks: list[dict[str, Any]] = []
            if has_indexed and not empty_scope:
                try:
                    _, chunks, _, _ = agent.retrieve_with_stages(
                        sq.question,
                        top_k=min(5, agent.config.final_top_k),
                        doc_ids=doc_ids,
                    )
                except EmbeddingMismatchError:
                    raise
                except Exception:
                    chunks = []
            table_summary = ""
            if sq.source_type == "data" and tables:
                first_tbl = tables[0]["table_name"].replace('"', '""')
                try:
                    table_summary = execute_table_query(
                        agent.store, f'SELECT * FROM "{first_tbl}" LIMIT 12'
                    )
                except Exception:
                    table_summary = ""

            if _cancelled():
                yield {
                    "type": "stopped",
                    "run_id": active_run_id,
                    "answer": "",
                    "thinking": "",
                    "findings": findings,
                    "sources": serialize_sources(collected_chunks),
                    "web_sources": web_sources,
                    "progress_steps": steps,
                    "latency_s": round(time.perf_counter() - t0, 3),
                }
                return

            _add_chunks(chunks)
            ms_loc = (time.perf_counter() - t_loc) * 1000.0
            step_obj = _progress_step(
                f"research_local_{sq.id}",
                f"Files: {sq.question[:68]}",
                ms=ms_loc,
                count=len(chunks),
            )
            steps.append(step_obj)
            finding = {
                "sub_id": sq.id,
                "question": sq.question,
                "source_type": sq.source_type,
                "summary_text": _compress_local_finding(sq, chunks, table_summary=table_summary),
                "web_hits": [],
                "doc_hits": chunks,
                "count": len(chunks),
            }
            findings.append(finding)
            yield {
                "type": "status",
                "stage": "reranking",
                "text": step_obj["label"],
                "step": step_obj,
            }
            yield {"type": "finding", "finding": finding}

    if _cancelled():
        yield {
            "type": "stopped",
            "run_id": active_run_id,
            "answer": "",
            "thinking": "",
            "findings": findings,
            "sources": serialize_sources(collected_chunks),
            "web_sources": web_sources,
            "progress_steps": steps,
            "latency_s": round(time.perf_counter() - t0, 3),
        }
        return

    # Phase C — Local Synthesis (streaming with per-token cancellation & CiteFix)
    serialized_docs = serialize_sources(collected_chunks)
    if serialized_docs or web_sources:
        yield {"type": "sources", "sources": serialized_docs}

    yield {
        "type": "status",
        "stage": "generating",
        "text": f"Synthesizing Deep Research report ({agent.config.llm_model})...",
        "step": _progress_step("synthesize", "Synthesizing cited report"),
    }

    today_str = datetime.now().strftime("%Y-%m-%d")
    has_both_tracks = bool(web_sources and (serialized_docs or (attachment_context or "").strip()))
    evidence_blocks = [str(f.get("summary_text") or "").strip() for f in findings if str(f.get("summary_text") or "").strip()]
    synth_sys = (
        f"You are Nullis Deep Research Analyst. Current date: {today_str}.\n"
        f"Write a thorough, direct, publication-grade Markdown report ({plan.output_format}) for the user's research objective: {plan.objective}\n"
        "Rules:\n"
        "1. Start immediately with an **Executive Summary** containing concrete answers, figures, dates, and conclusions.\n"
        "2. Organize remaining findings into crisp Markdown sections, bullet takeaways, and comparison tables where helpful.\n"
        "3. Cite web facts inline using exact `[Source Title](URL)` links verbatim from the Gathered Research Evidence below—never invent, shorten, or guess URLs. Cite local workspace documents inline using exact `[filename, p.X]` format.\n"
        + (
            "4. Both private documents and live web results are present: include a dedicated section `## Your Files vs. Live Web` containing a concise Markdown table (`| Topic / Metric | In Your Files | Current Live Web | Delta / Status |`) highlighting agreements, outdated figures/dates, missing clauses, or direct contradictions, citing `[filename, p.X]` and `[Source Title](URL)` inline.\n"
            if has_both_tracks
            else ""
        )
        + "5. Never open with generic boilerplate like 'Based on live web search...' or 'Based on the search results...'. State clearly any gaps or limitations in the evidence.\n"
        "6. Do not use emojis or decorative unicode icons unless the user explicitly asked for them.\n"
        '7. When comparing 3 or more items with verified numeric metrics (prices, benchmarks, scores, percentages, or timelines) present in the evidence, include a fenced ```chart JSON block using schema: {"type":"bar|horizontal_bar|line|pie|donut","title":"...","labels":[...],"values":[...]} with ONLY verified numbers.\n'
        "8. When dated sources conflict over time, prefer newer publication dates and state source dates explicitly when citing older figures.\n"
        "9. Every number, date, price, benchmark, or specific factual claim MUST come directly from the Gathered Research Evidence or Attached Files Context. Never fill gaps from unverified memory—if a detail is missing or unconfirmed in the sources, explicitly write 'Not verified in retrieved sources'."
    )

    synth_msgs: list[dict[str, Any]] = [{"role": "system", "content": synth_sys}]
    synth_msgs.extend(_pack_history_for_context(history, num_ctx=agent.config.num_ctx)[-8:])

    prompt_parts = [f"Research Topic: {question}"]
    if (custom_instruction or "").strip():
        prompt_parts.append(f"Additional user focus for this synthesis: {str(custom_instruction).strip()}")
    if (attachment_context or "").strip():
        prompt_parts.append(f"Attached Files Context:\n{str(attachment_context).strip()[:6000]}")
    if evidence_blocks:
        prompt_parts.append("Gathered Research Evidence:\n\n" + "\n\n---\n\n".join(evidence_blocks)[:16000])
    else:
        prompt_parts.append(
            "No external or workspace sources were retrieved for this topic. "
            "State clearly that live/local sources could not be retrieved, give only high-level framing if helpful, "
            "and do NOT invent URLs, citations, prices, dates, or specific statistics."
        )

    user_synth_msg: dict[str, Any] = {"role": "user", "content": "\n\n".join(prompt_parts)}
    clean_imgs = [str(im).strip() for im in (images or []) if str(im or "").strip()]
    if clean_imgs:
        user_synth_msg["images"] = clean_imgs
    synth_msgs.append(user_synth_msg)

    pseudo_state: dict[str, Any] = {}
    prepared_msgs = agent._prepare_llm_messages(
        synth_msgs, purpose="research_synthesis", pseudo_state=pseudo_state
    )

    thinking_buf: list[str] = []
    answer_buf: list[str] = []
    thinking_notified = False
    stream_gen = agent.provider.stream_chat(
        agent.config.llm_model,
        prepared_msgs,
        tools=None,
        temperature=min(0.15, float(agent.config.temperature)),
        num_ctx=agent.config.num_ctx,
        think=False,
    )
    try:
        for chunk in stream_gen:
            if _cancelled():
                _stream_close(stream_gen)
                partial_raw = agent._restore_pseudonymized_text(
                    "".join(answer_buf).strip(), pseudo_state
                )
                partial_clean = (
                    partial_raw if allow_emoji else strip_decorative_emojis(partial_raw)
                )
                yield {
                    "type": "stopped",
                    "run_id": active_run_id,
                    "answer": partial_clean,
                    "thinking": "".join(thinking_buf).strip(),
                    "findings": findings,
                    "sources": serialized_docs,
                    "web_sources": web_sources,
                    "progress_steps": steps,
                    "latency_s": round(time.perf_counter() - t0, 3),
                }
                return
            if chunk.kind == "thinking":
                if not thinking_notified:
                    thinking_notified = True
                    yield {"type": "status", "stage": "thinking", "text": "Thinking..."}
                thinking_buf.append(chunk.text)
                yield {"type": "thinking", "text": chunk.text}
            elif chunk.kind == "token":
                answer_buf.append(chunk.text)
                tok_out = chunk.text if allow_emoji else _EMOJI_STRIP_RE.sub("", chunk.text)
                if tok_out:
                    yield {"type": "token", "text": tok_out}
    finally:
        _stream_close(stream_gen)

    raw_final = agent._restore_pseudonymized_text("".join(answer_buf).strip(), pseudo_state)
    raw_final, _ = _normalize_chart_blocks_in_answer(raw_final)
    if not allow_emoji:
        raw_final = strip_decorative_emojis(raw_final)
    allowed_urls = _collect_allowed_urls(
        web_sources=web_sources,
        chunks=collected_chunks,
        texts=[
            question,
            str(attachment_context or ""),
            str(custom_instruction or ""),
            *(str(m.get("content") or "") for m in (history or [])),
            *evidence_blocks,
        ],
    )
    raw_final = _strip_ungrounded_urls(raw_final, allowed_urls)
    if not raw_final.strip():
        fallback_parts: list[str] = ["## Research Findings Summary\n"]
        for f in findings[:6]:
            fq = str(f.get("question") or "").strip()
            ft = str(f.get("summary_text") or "").strip()
            if fq and ft:
                fallback_parts.append(f"### {fq}\n{ft[:600]}")
        if len(fallback_parts) > 1:
            raw_final = "\n\n".join(fallback_parts)
        else:
            raw_final = "Research gathered evidence, but synthesis returned an empty report. Please try again."
        raw_final = _strip_ungrounded_urls(raw_final, allowed_urls)
        yield {"type": "token", "text": raw_final}

    attr_count = 0
    if collected_chunks and raw_final:
        final_answer, attr_count, verify_ms = agent._apply_citefix_attribution(
            raw_final, collected_chunks
        )
        steps.append(
            _progress_step(
                "verify",
                "Verified document citations",
                ms=verify_ms,
                count=attr_count,
            )
        )
    else:
        final_answer = raw_final

    top_score = max((float(h.get("rerank_score", 0.0)) for h in collected_chunks), default=0.0)
    result = AgentResult(
        answer=final_answer,
        thinking="".join(thinking_buf).strip(),
        tool_calls=[],
        retrieved_chunks=collected_chunks,
        top_rerank_score=top_score,
        latency_s=time.perf_counter() - t0,
        mode="research",
        provider=agent.provider.name,
        progress_steps=steps,
        auto_scoped=False,
        auto_attributed_count=attr_count,
        web_sources=web_sources,
    )
    followups = generate_research_followups(
        question, plan, findings, has_both_tracks=has_both_tracks
    )
    yield {"type": "sources", "sources": serialized_docs}
    yield {
        "type": "done",
        "result": result,
        "run_id": active_run_id,
        "findings": findings,
        "plan": plan.to_dict(),
        "followups": followups,
    }
