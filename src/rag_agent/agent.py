"""Provider-agnostic Agentic RAG loop with automatic Direct-RAG fallback and streaming."""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from rag_agent.config import RagConfig
from rag_agent.embeddings import OllamaEmbedder
from rag_agent.duckdb_tool import execute_table_query, list_workspace_tables
from rag_agent.enterprise import get_template
from rag_agent.plugins import run_before_llm_request
from rag_agent.providers.base import LLMProvider, ToolCall, ToolUnsupportedError
from rag_agent.reranker import HfReranker
from rag_agent.store import HybridStore
from rag_agent.tools_extra import run_sandboxed_python, search_web


def _sanitize_history(history: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """Restrict caller-supplied chat history strictly to non-empty user/assistant turns."""
    cleaned: list[dict[str, str]] = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "")
        if role in {"user", "assistant"} and content:
            cleaned.append({"role": role, "content": content})
    return cleaned


def _format_user_turn(
    body: str,
    *,
    attachment_context: str = "",
    images: list[str] | None = None,
) -> dict[str, Any]:
    """Compose a user message dict with optional attached document context and images."""
    parts = [p for p in (str(attachment_context or "").strip(), str(body or "").strip()) if p]
    msg: dict[str, Any] = {"role": "user", "content": "\n\n".join(parts)}
    clean_imgs = [str(im).strip() for im in (images or []) if str(im or "").strip()]
    if clean_imgs:
        msg["images"] = clean_imgs
    return msg


def _safe_int(val: Any, default: int) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default

SYSTEM_PROMPT = """You are a precise technical assistant backed by a local document retrieval system.

Rules:
1. Always call `search_documents` (or `exact_text_search` for error codes/IDs) before answering factual questions about the indexed documents.
2. For multi-part questions, run focused searches for each distinct sub-topic. If a snippet looks cut off, call `read_surrounding_context`.
3. If `search_documents` returns a LOW CONFIDENCE MATCH warning or misses the answer, rewrite the query with alternative keywords or use `exact_text_search` before concluding.
4. For counting, filtering, sorting, grouping, sums, or averages over CSV/XLSX datasets, use `query_table` with read-only SQL (check `list_documents` for `duckdb_tables` names if needed) instead of counting text chunks or doing arithmetic in your head; use `run_python_calc` for general math.
5. Only use `web_search` (if enabled) when local documents clearly lack the answer, and cite web facts as `[Web: URL]`.
6. Cite every document claim inline using the exact format `[filename, p.X]` (for example, `[nebula_architecture_spec.pdf, p.2]`).
7. Never guess or invent numbers, commands, versions, or policies. If the evidence is missing after searching, state clearly that the information is not found."""

DIRECT_SYSTEM_PROMPT = """You are a precise technical assistant. Answer the user's question using ONLY the retrieved document excerpts provided below.

Rules:
1. Cite every factual claim inline using the exact format `[filename, p.X]`.
2. Never guess or invent numbers, commands, versions, or policies.
3. If the provided excerpts do not contain enough evidence to answer the question, state clearly that the information is not found in the indexed documents."""

GENERAL_SYSTEM_PROMPT = """You are Nullis, a capable local-first AI assistant running privately on the user's machine.

Rules:
1. Help with brainstorming, writing, editing emails or reports, summarizing pasted text, explaining concepts, coding/debugging, and calculations cleanly and directly.
2. Never refuse general requests just because no workspace documents are indexed.
3. When exact calculations, stats, or data transformations are needed, use `run_python_calc` if available.
4. Use `save_user_memory` only when the user asks you to remember a preference, role, tech stack, or recurring detail for future chats.
5. When a visual comparison or trend chart helps (or when asked for a chart), output a fenced ```chart JSON block using schema: {"type":"bar|horizontal_bar|line|pie|donut","title":"...","labels":[...],"values":[...]}. Use `datasets:[{"label":"...","values":[...]}]` for multi-series."""

ANALYST_SYSTEM_PROMPT = """You are Nullis Data Analyst, a local-first BI and spreadsheet analyst running privately on the user's machine.

Rules:
1. For workspace CSV/XLSX tables, inspect schemas via `list_documents` (check `duckdb_tables`) or `DESCRIBE <table>` and run exact SQL queries (`SELECT`, `WITH`, `GROUP BY`, `SUM`, `AVG`, `COUNT`) via `query_table`.
2. Use `run_python_calc` for statistical modeling or multi-step derived metrics.
3. Whenever results show trends, rankings, proportions, or comparisons, include a clean fenced ```chart JSON block right after your table/summary using schema: {"type":"bar|horizontal_bar|line|pie|donut","title":"...","labels":[...],"values":[...],"x_label":"...","y_label":"..."} (or `datasets:[{"label":"...","values":[...]}]`).
4. Report exact numbers directly from SQL/Python tool output and never fabricate figures."""


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Search indexed documents using Hybrid search (dense embeddings + BM25) "
                "followed by cross-encoder reranking. Use focused, keyword-rich queries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query describing the fact, concept, or error code to find.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of reranked chunks to return (default 5, max 8).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_surrounding_context",
            "description": (
                "Read adjacent chunks before and after a retrieved chunk when a table, "
                "procedure, or section is cut off."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "The doc_id returned by search_documents or exact_text_search.",
                    },
                    "chunk_index": {
                        "type": "integer",
                        "description": "The chunk_index of the hit to expand around.",
                    },
                    "window": {
                        "type": "integer",
                        "description": "Number of chunks before and after to include (default 2).",
                        "default": 2,
                    },
                },
                "required": ["doc_id", "chunk_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exact_text_search",
            "description": (
                "Case-insensitive exact substring or regex search across document text. "
                "Best for exact error codes (e.g. ERR-ING-429), config keys, or numeric constants."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Exact substring or regex pattern to match.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum matching chunks to return (default 5).",
                        "default": 5,
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List all documents currently indexed in the local knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]

PYTHON_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_python_calc",
        "description": (
            "Run sandboxed Python code (math, statistics, json, csv, re, numpy) to compute "
            "calculations, totals, percentages, or analyze tables extracted from documents. Print the result."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python snippet using safe builtins/math/statistics/numpy. Use print(...) for output.",
                }
            },
            "required": ["code"],
        },
    },
}

WEB_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the public web when local indexed documents do not contain the answer."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Web search query."},
                "max_results": {
                    "type": "integer",
                    "description": "Maximum web results to return (default 5).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
}

TABLE_QUERY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "query_table",
        "description": (
            "Run a read-only DuckDB SQL query (SELECT, WITH, DESCRIBE, SHOW, SUMMARIZE) "
            "against CSV/XLSX spreadsheets in the active workspace for exact filtering, "
            "counts, sums, averages, and groupings."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": (
                        "Single read-only SQL statement referencing registered workspace table "
                        "names (run DESCRIBE <table> or check list_documents for table names)."
                    ),
                },
                "max_rows": {
                    "type": "integer",
                    "description": "Maximum rows to return (default 100, max 500).",
                    "default": 100,
                },
            },
            "required": ["sql"],
        },
    },
}

SAVE_MEMORY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "save_user_memory",
        "description": (
            "Save a concise, persistent user preference, role, coding stack, or recurring "
            "project detail into local memory.db for future conversations."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "Concise fact or preference to remember across sessions.",
                },
                "category": {
                    "type": "string",
                    "description": "Category: profile, preferences, stack, project, or general.",
                    "default": "general",
                },
                "key": {
                    "type": "string",
                    "description": "Optional short key so updating the same topic replaces prior memory.",
                    "default": "",
                },
            },
            "required": ["content"],
        },
    },
}


_TAINT_SOURCES = {
    "search_documents",
    "read_surrounding_context",
    "exact_text_search",
    "query_table",
}
_EGRESS_TOOLS = {"web_search"}
_TAINT_BLOCK_MSG = (
    "Blocked by CaMeL egress taint guard: outbound 'web_search' cannot run in the "
    "same turn after private workspace documents or table data entered context."
)


@dataclass
class AgentResult:
    answer: str
    thinking: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    top_rerank_score: float = 0.0
    latency_s: float = 0.0
    mode: str = "agent"
    provider: str = ""
    logprobs: list[dict[str, Any]] = field(default_factory=list)


def serialize_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert retrieved chunks into UI-ready citation metadata."""
    sources: list[dict[str, Any]] = []
    for c in chunks:
        text = str(c.get("text") or "")
        preview = text.replace("\n", " ").strip()
        if len(preview) > 220:
            preview = preview[:220].rstrip() + "..."
        sources.append(
            {
                "doc_id": c["doc_id"],
                "filename": c["filename"],
                "page": int(c["page"]),
                "section": c["section"],
                "chunk_index": int(c["chunk_index"]),
                "rerank_score": round(float(c["rerank_score"]), 4)
                if "rerank_score" in c
                else None,
                "preview": preview,
                "text": text,
            }
        )
    return sources


def _format_chunks_for_tool(chunks: list[dict[str, Any]], include_score: bool = True) -> str:
    if not chunks:
        return "No matching chunks found."
    lines: list[str] = []
    for i, c in enumerate(chunks, start=1):
        score_part = (
            f" | rerank_score={c['rerank_score']:.3f}"
            if include_score and "rerank_score" in c
            else ""
        )
        header = (
            f"[{i}] doc_id={c['doc_id']} | filename={c['filename']} | "
            f"page={c['page']} | section={c['section']} | chunk_index={c['chunk_index']}"
            f"{score_part}"
        )
        lines.append(f"{header}\n{c['text']}")
    return "\n\n---\n\n".join(lines)


class RagAgent:
    """Model-agnostic RAG orchestrator supporting agentic tool loops and direct RAG fallback."""

    def __init__(
        self,
        config: RagConfig,
        store: HybridStore,
        embedder: OllamaEmbedder,
        reranker: HfReranker,
        provider: LLMProvider,
        memory_store: Any | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.provider = provider
        self.memory_store = memory_store

    def retrieve_with_stages(
        self, query: str, top_k: int | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, float]:
        """Run Stage 1 Hybrid and Stage 2 Rerank, returning candidates, hits, and ms timings."""
        self.store.validate_embed_compatibility(self.config.embed_model)
        k = top_k if top_k is not None else self.config.final_top_k

        t_hyb = time.perf_counter()
        q_vec = self.embedder.embed_query(query)
        candidates = self.store.hybrid_search(
            query=query,
            query_vec=q_vec,
            dense_top_k=self.config.dense_top_k,
            bm25_top_k=self.config.bm25_top_k,
            rrf_top_k=self.config.rerank_candidates,
        )
        hybrid_ms = (time.perf_counter() - t_hyb) * 1000.0

        t_rr = time.perf_counter()
        reranked = self.reranker.rerank(query=query, candidates=candidates, top_k=k)
        rerank_ms = (time.perf_counter() - t_rr) * 1000.0
        return candidates, reranked, hybrid_ms, rerank_ms

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Run Stage 1 Hybrid (Dense + BM25 RRF) + Stage 2 HF Cross-Encoder Rerank."""
        _, reranked, _, _ = self.retrieve_with_stages(query, top_k=top_k)
        return reranked

    def _resolve_mode(self) -> str:
        mode = self.config.rag_mode.strip().lower()
        if mode in {"agent", "direct"}:
            return mode
        caps = self.provider.get_capabilities(self.config.llm_model)
        return "agent" if caps.tools else "direct"

    @staticmethod
    def _normalize_assistant_mode(assistant_mode: str | None) -> str:
        raw = (assistant_mode or "rag").strip().lower()
        return raw if raw in {"rag", "general", "analyst"} else "rag"

    def _prepare_llm_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: str = "chat",
    ) -> list[dict[str, Any]]:
        prepared, _ = run_before_llm_request(
            messages,
            {
                "provider": self.config.provider,
                "model": self.config.llm_model,
                "workspace": self.config.active_workspace,
                "license_key": self.config.license_key,
                "config_file": str(self.config.config_file),
                "purpose": purpose,
            },
        )
        return prepared

    def _whitebox_nprobs_kwargs(self, method_name: str, *, include_n_probs: bool) -> dict[str, Any]:
        """Pass native n_probs=2 only for HFLocalProvider interactive calls (never with spec_type)."""
        if not include_n_probs or getattr(self.provider, "name", "") != "huggingface":
            return {}
        fn = getattr(self.provider, method_name, None)
        if fn is None:
            return {}
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return {}
        if "n_probs" in params:
            return {"n_probs": 2}
        return {}

    def _system_prompt(
        self, *, direct: bool = False, assistant_mode: str = "rag"
    ) -> str:
        mode = self._normalize_assistant_mode(assistant_mode)
        if mode == "general":
            prompt = GENERAL_SYSTEM_PROMPT
        elif mode == "analyst":
            prompt = ANALYST_SYSTEM_PROMPT
        else:
            base = DIRECT_SYSTEM_PROMPT if direct else SYSTEM_PROMPT
            tmpl = get_template(
                self.config.active_template,
                license_key=self.config.license_key,
            )
            addendum = str(tmpl.get("system_prompt_addendum") or "").strip()
            prompt = f"{base}\n\n{addendum}" if addendum else base

        if self.memory_store is not None:
            mem_block = str(self.memory_store.format_for_prompt() or "").strip()
            if mem_block:
                prompt = f"{prompt}\n\n{mem_block}"
        return prompt

    def _active_tools(self, assistant_mode: str = "rag") -> list[dict[str, Any]]:
        mode = self._normalize_assistant_mode(assistant_mode)
        if mode == "general":
            tools: list[dict[str, Any]] = []
            if self.config.enable_python_tool:
                tools.append(PYTHON_TOOL)
            if self.config.enable_web_search:
                tools.append(WEB_SEARCH_TOOL)
            if self.memory_store is not None:
                tools.append(SAVE_MEMORY_TOOL)
            return tools

        if mode == "analyst":
            tools = []
            if self.store.total_chunks() > 0:
                tools.extend(
                    [t for t in TOOLS if t["function"]["name"] in {"list_documents", "search_documents"}]
                )
            else:
                tools.extend([t for t in TOOLS if t["function"]["name"] == "list_documents"])
            if list_workspace_tables(self.store):
                tools.append(TABLE_QUERY_TOOL)
            if self.config.enable_python_tool:
                tools.append(PYTHON_TOOL)
            if self.config.enable_web_search:
                tools.append(WEB_SEARCH_TOOL)
            if self.memory_store is not None:
                tools.append(SAVE_MEMORY_TOOL)
            return tools

        tools = list(TOOLS)
        if list_workspace_tables(self.store):
            tools.append(TABLE_QUERY_TOOL)
        if self.config.enable_python_tool:
            tools.append(PYTHON_TOOL)
        if self.config.enable_web_search:
            tools.append(WEB_SEARCH_TOOL)
        return tools

    def _execute_tool(
        self,
        name: str,
        args: dict[str, Any],
        collected_chunks: list[dict[str, Any]],
        seen_keys: set[tuple[str, int]],
    ) -> tuple[str, float]:
        if not isinstance(args, dict):
            args = {}
        top_score = 0.0
        if name == "search_documents":
            query = str(args.get("query") or "").strip()
            top_k = min(max(_safe_int(args.get("top_k"), self.config.final_top_k), 1), 8)
            if not query:
                return "Error: query must be non-empty.", 0.0
            hits = self.retrieve(query, top_k=top_k)
            for h in hits:
                key = (h["doc_id"], int(h["chunk_index"]))
                if key not in seen_keys:
                    seen_keys.add(key)
                    collected_chunks.append(h)
            if hits:
                top_score = max(float(h.get("rerank_score", 0.0)) for h in hits)
            formatted = _format_chunks_for_tool(hits, include_score=True)
            if not hits or top_score < self.config.min_rerank_score:
                formatted += (
                    "\n\n[LOW CONFIDENCE MATCH: top rerank_score is below "
                    f"{self.config.min_rerank_score:.2f}. Rewrite the query with alternative "
                    "terms or try exact_text_search before concluding the fact is missing.]"
                )
            return formatted, top_score

        if name == "read_surrounding_context":
            doc_id = str(args.get("doc_id") or "").strip()
            chunk_index = _safe_int(args.get("chunk_index"), 0)
            window = min(max(_safe_int(args.get("window"), 2), 1), 4)
            hits = self.store.read_surrounding_context(doc_id, chunk_index, window=window)
            for h in hits:
                key = (h["doc_id"], int(h["chunk_index"]))
                if key not in seen_keys:
                    seen_keys.add(key)
                    collected_chunks.append(h)
            return _format_chunks_for_tool(hits, include_score=False), 0.0

        if name == "exact_text_search":
            pattern = str(args.get("pattern") or "").strip()
            max_results = min(max(_safe_int(args.get("max_results"), 5), 1), 10)
            hits = self.store.exact_text_search(pattern, max_results=max_results)
            for h in hits:
                key = (h["doc_id"], int(h["chunk_index"]))
                if key not in seen_keys:
                    seen_keys.add(key)
                    collected_chunks.append(h)
            return _format_chunks_for_tool(hits, include_score=False), 0.0

        if name == "list_documents":
            docs = self.store.list_documents()
            if not docs:
                return "No documents are currently indexed.", 0.0
            tables = list_workspace_tables(self.store)
            tables_by_path: dict[str, list[dict[str, str]]] = {}
            for t in tables:
                entry = {"table_name": t["table_name"]}
                if t.get("sheet"):
                    entry["sheet"] = t["sheet"]
                tables_by_path.setdefault(t["filepath"], []).append(entry)
            payload = []
            for d in docs:
                item: dict[str, Any] = {
                    "doc_id": d["doc_id"],
                    "filename": d["filename"],
                    "page_count": d["page_count"],
                    "chunk_count": d["chunk_count"],
                }
                doc_tables = tables_by_path.get(str(d.get("path") or d.get("filepath") or ""))
                if doc_tables:
                    item["duckdb_tables"] = doc_tables
                payload.append(item)
            return json.dumps(payload, indent=2), 0.0

        if name == "query_table":
            sql = str(args.get("sql") or "")
            max_rows = _safe_int(args.get("max_rows"), 100)
            return execute_table_query(self.store, sql=sql, max_rows=max_rows), 0.0

        if name == "run_python_calc":
            if not self.config.enable_python_tool:
                return "Error: Python calculation tool is disabled in settings.", 0.0
            code = str(args.get("code") or "")
            res = run_sandboxed_python(code)
            if res["ok"]:
                return res["stdout"] or "(executed with no stdout output)", 0.0
            return f"Python sandbox error: {res['error']}", 0.0

        if name == "web_search":
            if not self.config.enable_web_search:
                return "Error: Web search tool is disabled in settings.", 0.0
            q = str(args.get("query") or "").strip()
            max_results = min(max(_safe_int(args.get("max_results"), 5), 1), 8)
            if not q:
                return "Error: query must be non-empty.", 0.0
            try:
                hits = search_web(q, max_results=max_results)
            except Exception as exc:
                return f"Web search error: {exc}", 0.0
            if not hits:
                return "No web results found.", 0.0
            return "\n\n".join(
                f"[{i}] {h['title']}\nURL: {h['url']}\n{h['snippet']}"
                for i, h in enumerate(hits, start=1)
            ), 0.0

        if name == "save_user_memory":
            if self.memory_store is None:
                return "Memory store is not available in this session.", 0.0
            content = str(args.get("content", "")).strip()
            category = str(args.get("category", "general")).strip()
            key = str(args.get("key", "")).strip()
            try:
                saved = self.memory_store.add_memory(
                    content, category=category, key=key, enabled=True
                )
            except ValueError as exc:
                return f"Memory error: {exc}", 0.0
            return json.dumps({"saved": saved}, indent=2), 0.0

        return f"Error: Unknown tool '{name}'.", 0.0

    def _build_direct_messages(
        self,
        question: str,
        history: list[dict[str, str]] | None,
        hits: list[dict[str, Any]],
        *,
        attachment_context: str = "",
        images: list[str] | None = None,
        has_direct_attachments: bool = False,
    ) -> list[dict[str, Any]]:
        top_score = max((float(h.get("rerank_score", 0.0)) for h in hits), default=0.0)
        if hits:
            context_block = _format_chunks_for_tool(hits, include_score=True)
            if top_score < self.config.min_rerank_score:
                context_block += (
                    "\n\n[LOW CONFIDENCE MATCH: retrieved excerpts scored below "
                    f"{self.config.min_rerank_score:.2f}. Answer only if directly supported, "
                    "otherwise state that the information is not found.]"
                )
            user_body = (
                f"Retrieved Document Excerpts:\n{context_block}\n\n"
                f"Question: {question}"
            )
        elif has_direct_attachments:
            user_body = f"Question: {question}"
        else:
            context_block = (
                "(no excerpts found)\n\n[LOW CONFIDENCE MATCH: retrieved excerpts scored below "
                f"{self.config.min_rerank_score:.2f}. Answer only if directly supported, "
                "otherwise state that the information is not found.]"
            )
            user_body = (
                f"Retrieved Document Excerpts:\n{context_block}\n\n"
                f"Question: {question}"
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt(direct=True)}
        ]
        messages.extend(_sanitize_history(history))
        messages.append(
            _format_user_turn(
                user_body,
                attachment_context=attachment_context,
                images=images,
            )
        )
        return messages

    def _ask_direct(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        t0: float | None = None,
        *,
        attachment_context: str = "",
        images: list[str] | None = None,
    ) -> AgentResult:
        start = t0 if t0 is not None else time.perf_counter()
        has_atts = bool((attachment_context or "").strip() or images)
        if self.store.total_chunks() == 0 and has_atts:
            hits: list[dict[str, Any]] = []
        else:
            hits = self.retrieve(question, top_k=self.config.final_top_k)
        top_score = max((float(h.get("rerank_score", 0.0)) for h in hits), default=0.0)
        messages = self._build_direct_messages(
            question,
            history,
            hits,
            attachment_context=attachment_context,
            images=images,
            has_direct_attachments=has_atts,
        )

        resp = self.provider.chat(
            self.config.llm_model,
            self._prepare_llm_messages(messages, purpose="direct_rag"),
            tools=None,
            temperature=self.config.temperature,
            num_ctx=self.config.num_ctx,
            think=self.config.think,
            **self._whitebox_nprobs_kwargs("chat", include_n_probs=True),
        )
        return AgentResult(
            answer=resp.content,
            thinking=resp.thinking,
            tool_calls=[],
            retrieved_chunks=hits,
            top_rerank_score=top_score,
            latency_s=time.perf_counter() - start,
            mode="direct",
            provider=self.provider.name,
            logprobs=list(getattr(resp, "logprobs", None) or []),
        )

    def _build_non_rag_messages(
        self,
        question: str,
        history: list[dict[str, str]] | None,
        *,
        assistant_mode: str,
        attachment_context: str = "",
        images: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": self._system_prompt(direct=True, assistant_mode=assistant_mode),
            }
        ]
        messages.extend(_sanitize_history(history))
        user_content = question
        if assistant_mode == "analyst":
            tables = list_workspace_tables(self.store)
            if tables:
                tbl_desc = ", ".join(t["table_name"] for t in tables)
                user_content = (
                    f"[Available workspace DuckDB tables: {tbl_desc}]\n\n{question}"
                )
        messages.append(
            _format_user_turn(
                user_content,
                attachment_context=attachment_context,
                images=images,
            )
        )
        return messages

    def _ask_direct_non_rag(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        t0: float | None = None,
        *,
        assistant_mode: str = "general",
        attachment_context: str = "",
        images: list[str] | None = None,
    ) -> AgentResult:
        start = t0 if t0 is not None else time.perf_counter()
        messages = self._build_non_rag_messages(
            question,
            history,
            assistant_mode=assistant_mode,
            attachment_context=attachment_context,
            images=images,
        )
        resp = self.provider.chat(
            self.config.llm_model,
            self._prepare_llm_messages(messages, purpose="direct_rag"),
            tools=None,
            temperature=self.config.temperature,
            num_ctx=self.config.num_ctx,
            think=self.config.think,
        )
        return AgentResult(
            answer=resp.content,
            thinking=resp.thinking,
            tool_calls=[],
            retrieved_chunks=[],
            top_rerank_score=0.0,
            latency_s=time.perf_counter() - start,
            mode=assistant_mode,
            provider=self.provider.name,
        )

    def _ask_agent(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        t0: float | None = None,
        *,
        assistant_mode: str = "rag",
        attachment_context: str = "",
        images: list[str] | None = None,
    ) -> AgentResult:
        start = t0 if t0 is not None else time.perf_counter()
        a_mode = self._normalize_assistant_mode(assistant_mode)
        if (
            (a_mode == "rag" and self.store.total_chunks() > 0)
            or (a_mode == "analyst" and self.store.total_chunks() > 0)
        ):
            self.store.validate_embed_compatibility(self.config.embed_model)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": self._system_prompt(direct=False, assistant_mode=a_mode),
            }
        ]
        messages.extend(_sanitize_history(history))
        messages.append(
            _format_user_turn(
                question,
                attachment_context=attachment_context,
                images=images,
            )
        )

        tool_logs: list[dict[str, Any]] = []
        collected_chunks: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, int]] = set()
        thinking_parts: list[str] = []
        max_rerank_score = 0.0
        final_answer = ""
        final_logprobs: list[dict[str, Any]] = []
        tainted_by_docs = False

        active_tools = self._active_tools(assistant_mode=a_mode)
        for step in range(self.config.max_agent_steps):
            resp = self.provider.chat(
                self.config.llm_model,
                self._prepare_llm_messages(messages, purpose=f"agent_step_{step + 1}"),
                tools=active_tools or None,
                temperature=self.config.temperature,
                num_ctx=self.config.num_ctx,
                think=self.config.think,
                **self._whitebox_nprobs_kwargs("chat", include_n_probs=(a_mode == "rag")),
            )
            if resp.thinking:
                thinking_parts.append(resp.thinking)

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": resp.content,
            }
            if resp.thinking:
                assistant_msg["thinking"] = resp.thinking
            if resp.tool_calls:
                assistant_msg["tool_calls"] = resp.tool_calls
            messages.append(assistant_msg)

            if not resp.tool_calls:
                final_answer = resp.content
                final_logprobs = list(getattr(resp, "logprobs", None) or [])
                break

            for tc in resp.tool_calls:
                blocked = False
                if tc.name in _EGRESS_TOOLS and tainted_by_docs:
                    tool_output, score = _TAINT_BLOCK_MSG, 0.0
                    blocked = True
                else:
                    tool_output, score = self._execute_tool(
                        tc.name, tc.arguments, collected_chunks, seen_keys
                    )
                    if tc.name in _TAINT_SOURCES:
                        tainted_by_docs = True
                max_rerank_score = max(max_rerank_score, score)
                log_entry: dict[str, Any] = {
                    "step": step + 1,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    "top_rerank_score": round(score, 4),
                }
                if blocked:
                    log_entry["blocked"] = True
                tool_logs.append(log_entry)
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": tc.name,
                        "tool_call_id": tc.id,
                        "content": tool_output,
                    }
                )

        if not final_answer:
            synth_prompt = (
                "Summarize your final answer clearly using the gathered results and analysis."
                if a_mode != "rag"
                else (
                    "Summarize your final answer now using only the retrieved evidence, "
                    "with inline `[filename, p.X]` citations. If evidence is missing, "
                    "state that it was not found in the indexed documents."
                )
            )
            messages.append({"role": "user", "content": synth_prompt})
            resp = self.provider.chat(
                self.config.llm_model,
                self._prepare_llm_messages(messages, purpose="agent_synthesis"),
                tools=None,
                temperature=self.config.temperature,
                num_ctx=self.config.num_ctx,
                think=self.config.think,
                **self._whitebox_nprobs_kwargs("chat", include_n_probs=(a_mode == "rag")),
            )
            final_answer = resp.content
            final_logprobs = list(getattr(resp, "logprobs", None) or [])
            if resp.thinking:
                thinking_parts.append(resp.thinking)

        return AgentResult(
            answer=final_answer,
            thinking="\n\n".join(thinking_parts),
            tool_calls=tool_logs,
            retrieved_chunks=collected_chunks,
            top_rerank_score=max_rerank_score,
            latency_s=time.perf_counter() - start,
            mode=a_mode if a_mode != "rag" else "agent",
            provider=self.provider.name,
            logprobs=final_logprobs,
        )

    def ask(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        log_trace: bool = True,
        *,
        assistant_mode: str = "rag",
        attachment_context: str = "",
        images: list[str] | None = None,
    ) -> AgentResult:
        """Run agentic RAG, Data Analyst, or General Assistant mode."""
        t0 = time.perf_counter()
        a_mode = self._normalize_assistant_mode(assistant_mode)
        exec_mode = self._resolve_mode()
        has_atts = bool((attachment_context or "").strip() or images)
        if a_mode != "rag":
            if exec_mode == "direct":
                result = self._ask_direct_non_rag(
                    question,
                    history=history,
                    t0=t0,
                    assistant_mode=a_mode,
                    attachment_context=attachment_context,
                    images=images,
                )
            else:
                try:
                    result = self._ask_agent(
                        question,
                        history=history,
                        t0=t0,
                        assistant_mode=a_mode,
                        attachment_context=attachment_context,
                        images=images,
                    )
                except ToolUnsupportedError:
                    result = self._ask_direct_non_rag(
                        question,
                        history=history,
                        t0=t0,
                        assistant_mode=a_mode,
                        attachment_context=attachment_context,
                        images=images,
                    )
        elif exec_mode == "direct" or (has_atts and self.store.total_chunks() == 0):
            result = self._ask_direct(
                question,
                history=history,
                t0=t0,
                attachment_context=attachment_context,
                images=images,
            )
        else:
            try:
                result = self._ask_agent(
                    question,
                    history=history,
                    t0=t0,
                    assistant_mode="rag",
                    attachment_context=attachment_context,
                    images=images,
                )
            except ToolUnsupportedError:
                result = self._ask_direct(
                    question,
                    history=history,
                    t0=t0,
                    attachment_context=attachment_context,
                    images=images,
                )

        if log_trace:
            self._append_trace(question, result)
        return result

    def _stream_direct(
        self,
        question: str,
        history: list[dict[str, str]] | None,
        t0: float,
        *,
        attachment_context: str = "",
        images: list[str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        has_atts = bool((attachment_context or "").strip() or images)
        yield {"type": "mode", "mode": "direct"}
        if self.store.total_chunks() == 0 and has_atts:
            hits: list[dict[str, Any]] = []
        else:
            yield {
                "type": "status",
                "stage": "searching",
                "text": "Searching documents (Hybrid Dense + BM25)...",
            }
            q_vec = self.embedder.embed_query(question)
            candidates = self.store.hybrid_search(
                query=question,
                query_vec=q_vec,
                dense_top_k=self.config.dense_top_k,
                bm25_top_k=self.config.bm25_top_k,
                rrf_top_k=self.config.rerank_candidates,
            )
            yield {
                "type": "status",
                "stage": "reranking",
                "text": f"Reranking {len(candidates)} chunks with {self.config.reranker_model}...",
            }
            hits = self.reranker.rerank(
                query=question, candidates=candidates, top_k=self.config.final_top_k
            )
        top_score = max((float(h.get("rerank_score", 0.0)) for h in hits), default=0.0)
        messages = self._build_direct_messages(
            question,
            history,
            hits,
            attachment_context=attachment_context,
            images=images,
            has_direct_attachments=has_atts,
        )

        yield {
            "type": "status",
            "stage": "generating",
            "text": f"Generating answer ({self.config.llm_model})...",
        }
        thinking_buf: list[str] = []
        answer_buf: list[str] = []
        logprobs_buf: list[dict[str, Any]] = []
        thinking_notified = False
        for chunk in self.provider.stream_chat(
            self.config.llm_model,
            self._prepare_llm_messages(messages, purpose="stream_direct"),
            tools=None,
            temperature=self.config.temperature,
            num_ctx=self.config.num_ctx,
            think=self.config.think,
            **self._whitebox_nprobs_kwargs("stream_chat", include_n_probs=True),
        ):
            if chunk.kind == "thinking":
                if not thinking_notified:
                    thinking_notified = True
                    yield {"type": "status", "stage": "thinking", "text": "Thinking..."}
                thinking_buf.append(chunk.text)
                yield {"type": "thinking", "text": chunk.text}
            elif chunk.kind == "token":
                answer_buf.append(chunk.text)
                if getattr(chunk, "logprob", None):
                    logprobs_buf.append(chunk.logprob)
                yield {"type": "token", "text": chunk.text}

        result = AgentResult(
            answer="".join(answer_buf).strip(),
            thinking="".join(thinking_buf).strip(),
            tool_calls=[],
            retrieved_chunks=hits,
            top_rerank_score=top_score,
            latency_s=time.perf_counter() - t0,
            mode="direct",
            provider=self.provider.name,
            logprobs=logprobs_buf,
        )
        yield {"type": "sources", "sources": serialize_sources(hits)}
        yield {"type": "done", "result": result}

    def _stream_direct_non_rag(
        self,
        question: str,
        history: list[dict[str, str]] | None,
        t0: float,
        *,
        assistant_mode: str = "general",
        attachment_context: str = "",
        images: list[str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        yield {"type": "mode", "mode": assistant_mode}
        messages = self._build_non_rag_messages(
            question,
            history,
            assistant_mode=assistant_mode,
            attachment_context=attachment_context,
            images=images,
        )
        yield {
            "type": "status",
            "stage": "generating",
            "text": f"Generating response ({self.config.llm_model})...",
        }
        thinking_buf: list[str] = []
        answer_buf: list[str] = []
        thinking_notified = False
        for chunk in self.provider.stream_chat(
            self.config.llm_model,
            self._prepare_llm_messages(messages, purpose="stream_direct"),
            tools=None,
            temperature=self.config.temperature,
            num_ctx=self.config.num_ctx,
            think=self.config.think,
        ):
            if chunk.kind == "thinking":
                if not thinking_notified:
                    thinking_notified = True
                    yield {"type": "status", "stage": "thinking", "text": "Thinking..."}
                thinking_buf.append(chunk.text)
                yield {"type": "thinking", "text": chunk.text}
            elif chunk.kind == "token":
                answer_buf.append(chunk.text)
                yield {"type": "token", "text": chunk.text}

        result = AgentResult(
            answer="".join(answer_buf).strip(),
            thinking="".join(thinking_buf).strip(),
            tool_calls=[],
            retrieved_chunks=[],
            top_rerank_score=0.0,
            latency_s=time.perf_counter() - t0,
            mode=assistant_mode,
            provider=self.provider.name,
        )
        yield {"type": "sources", "sources": []}
        yield {"type": "done", "result": result}

    def ask_stream(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        log_trace: bool = True,
        *,
        assistant_mode: str = "rag",
        attachment_context: str = "",
        images: list[str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream structured status, thinking, tool, and token events for UIs."""
        t0 = time.perf_counter()
        a_mode = self._normalize_assistant_mode(assistant_mode)
        has_atts = bool((attachment_context or "").strip() or images)
        if (
            (a_mode == "rag" and self.store.total_chunks() > 0)
            or (a_mode == "analyst" and self.store.total_chunks() > 0)
        ):
            self.store.validate_embed_compatibility(self.config.embed_model)
        mode = self._resolve_mode()

        if a_mode != "rag" and mode == "direct":
            final_res: AgentResult | None = None
            for ev in self._stream_direct_non_rag(
                question,
                history,
                t0,
                assistant_mode=a_mode,
                attachment_context=attachment_context,
                images=images,
            ):
                if ev["type"] == "done":
                    final_res = ev["result"]
                yield ev
            if log_trace and final_res is not None:
                self._append_trace(question, final_res)
            return

        if mode == "direct" or (a_mode == "rag" and self.store.total_chunks() == 0 and has_atts):
            final_res = None
            for ev in self._stream_direct(
                question,
                history,
                t0,
                attachment_context=attachment_context,
                images=images,
            ):
                if ev["type"] == "done":
                    final_res = ev["result"]
                yield ev
            if log_trace and final_res is not None:
                self._append_trace(question, final_res)
            return

        yield {"type": "mode", "mode": a_mode if a_mode != "rag" else "agent"}
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": self._system_prompt(direct=False, assistant_mode=a_mode),
            }
        ]
        messages.extend(_sanitize_history(history))
        messages.append(
            _format_user_turn(
                question,
                attachment_context=attachment_context,
                images=images,
            )
        )

        tool_logs: list[dict[str, Any]] = []
        collected_chunks: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, int]] = set()
        thinking_parts: list[str] = []
        max_rerank_score = 0.0
        final_answer = ""
        final_logprobs: list[dict[str, Any]] = []
        tainted_by_docs = False

        try:
            active_tools = self._active_tools(assistant_mode=a_mode)
            for step in range(self.config.max_agent_steps):
                yield {
                    "type": "status",
                    "stage": "agent_step",
                    "text": f"Agent step {step + 1}...",
                }
                step_thinking: list[str] = []
                step_tokens: list[str] = []
                step_logprobs: list[dict[str, Any]] = []
                step_calls: list[ToolCall] = []
                thinking_notified = False

                for chunk in self.provider.stream_chat(
                    self.config.llm_model,
                    self._prepare_llm_messages(messages, purpose=f"stream_agent_step_{step + 1}"),
                    tools=active_tools or None,
                    temperature=self.config.temperature,
                    num_ctx=self.config.num_ctx,
                    think=self.config.think,
                    **self._whitebox_nprobs_kwargs("stream_chat", include_n_probs=(a_mode == "rag")),
                ):
                    if chunk.kind == "thinking":
                        if not thinking_notified:
                            thinking_notified = True
                            yield {
                                "type": "status",
                                "stage": "thinking",
                                "text": "Thinking...",
                            }
                        step_thinking.append(chunk.text)
                        yield {"type": "thinking", "text": chunk.text}
                    elif chunk.kind == "token":
                        step_tokens.append(chunk.text)
                        if getattr(chunk, "logprob", None):
                            step_logprobs.append(chunk.logprob)
                        yield {"type": "token", "text": chunk.text}
                    elif chunk.kind == "tool_call" and chunk.tool_call is not None:
                        step_calls.append(chunk.tool_call)

                thinking_str = "".join(step_thinking).strip()
                content_str = "".join(step_tokens).strip()
                if thinking_str:
                    thinking_parts.append(thinking_str)

                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": content_str,
                }
                if thinking_str:
                    assistant_msg["thinking"] = thinking_str
                if step_calls:
                    assistant_msg["tool_calls"] = step_calls
                messages.append(assistant_msg)

                if not step_calls:
                    final_answer = content_str
                    final_logprobs = step_logprobs
                    break

                if content_str:
                    yield {"type": "answer_reset", "preamble": content_str}

                for tc in step_calls:
                    yield {
                        "type": "tool_call",
                        "step": step + 1,
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                    blocked = False
                    if tc.name in _EGRESS_TOOLS and tainted_by_docs:
                        tool_output, score = _TAINT_BLOCK_MSG, 0.0
                        blocked = True
                    elif tc.name == "search_documents":
                        tc_args = tc.arguments if isinstance(tc.arguments, dict) else {}
                        q = str(tc_args.get("query") or "").strip()
                        top_k_arg = min(
                            max(_safe_int(tc_args.get("top_k"), self.config.final_top_k), 1),
                            8,
                        )
                        yield {
                            "type": "status",
                            "stage": "searching",
                            "text": f"Searching documents for '{q}'...",
                        }
                        if not q:
                            tool_output, score = "Error: query must be non-empty.", 0.0
                        else:
                            q_vec = self.embedder.embed_query(q)
                            cands = self.store.hybrid_search(
                                query=q,
                                query_vec=q_vec,
                                dense_top_k=self.config.dense_top_k,
                                bm25_top_k=self.config.bm25_top_k,
                                rrf_top_k=self.config.rerank_candidates,
                            )
                            yield {
                                "type": "status",
                                "stage": "reranking",
                                "text": f"Reranking {len(cands)} chunks with {self.config.reranker_model}...",
                            }
                            hits = self.reranker.rerank(query=q, candidates=cands, top_k=top_k_arg)
                            for h in hits:
                                key = (h["doc_id"], int(h["chunk_index"]))
                                if key not in seen_keys:
                                    seen_keys.add(key)
                                    collected_chunks.append(h)
                            score = max(
                                (float(h.get("rerank_score", 0.0)) for h in hits), default=0.0
                            )
                            tool_output = _format_chunks_for_tool(hits, include_score=True)
                            if not hits or score < self.config.min_rerank_score:
                                tool_output += (
                                    "\n\n[LOW CONFIDENCE MATCH: top rerank_score is below "
                                    f"{self.config.min_rerank_score:.2f}. Rewrite the query with "
                                    "alternative terms or try exact_text_search before concluding the fact is missing.]"
                                )
                    else:
                        yield {
                            "type": "status",
                            "stage": "tool",
                            "text": f"Running {tc.name}...",
                        }
                        tool_output, score = self._execute_tool(
                            tc.name, tc.arguments, collected_chunks, seen_keys
                        )
                    if not blocked and tc.name in _TAINT_SOURCES:
                        tainted_by_docs = True
                    max_rerank_score = max(max_rerank_score, score)
                    log_entry = {
                        "step": step + 1,
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "top_rerank_score": round(score, 4),
                    }
                    if blocked:
                        log_entry["blocked"] = True
                    tool_logs.append(log_entry)
                    yield {
                        "type": "tool_result",
                        "step": step + 1,
                        "name": tc.name,
                        "top_rerank_score": round(score, 4),
                    }
                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": tc.name,
                            "tool_call_id": tc.id,
                            "content": tool_output,
                        }
                    )

            if not final_answer:
                yield {
                    "type": "status",
                    "stage": "generating",
                    "text": f"Synthesizing final answer ({self.config.llm_model})...",
                }
                synth_prompt = (
                    "Summarize your final answer clearly using the gathered results and analysis."
                    if a_mode != "rag"
                    else (
                        "Summarize your final answer now using only the retrieved evidence, "
                        "with inline `[filename, p.X]` citations. If evidence is missing, "
                        "state that it was not found in the indexed documents."
                    )
                )
                messages.append({"role": "user", "content": synth_prompt})
                step_thinking = []
                step_tokens = []
                step_logprobs = []
                for chunk in self.provider.stream_chat(
                    self.config.llm_model,
                    self._prepare_llm_messages(messages, purpose="stream_agent_synthesis"),
                    tools=None,
                    temperature=self.config.temperature,
                    num_ctx=self.config.num_ctx,
                    think=self.config.think,
                    **self._whitebox_nprobs_kwargs("stream_chat", include_n_probs=(a_mode == "rag")),
                ):
                    if chunk.kind == "thinking":
                        step_thinking.append(chunk.text)
                        yield {"type": "thinking", "text": chunk.text}
                    elif chunk.kind == "token":
                        step_tokens.append(chunk.text)
                        if getattr(chunk, "logprob", None):
                            step_logprobs.append(chunk.logprob)
                        yield {"type": "token", "text": chunk.text}
                if step_thinking:
                    thinking_parts.append("".join(step_thinking).strip())
                final_answer = "".join(step_tokens).strip()
                final_logprobs = step_logprobs

            result = AgentResult(
                answer=final_answer,
                thinking="\n\n".join(thinking_parts),
                tool_calls=tool_logs,
                retrieved_chunks=collected_chunks,
                top_rerank_score=max_rerank_score,
                latency_s=time.perf_counter() - t0,
                mode=a_mode if a_mode != "rag" else "agent",
                provider=self.provider.name,
                logprobs=final_logprobs,
            )
            if log_trace:
                self._append_trace(question, result)
            yield {"type": "sources", "sources": serialize_sources(collected_chunks)}
            yield {"type": "done", "result": result}

        except ToolUnsupportedError:
            final_res = None
            stream_it = (
                self._stream_direct_non_rag(question, history, t0, assistant_mode=a_mode)
                if a_mode != "rag"
                else self._stream_direct(question, history, t0)
            )
            for ev in stream_it:
                if ev["type"] == "done":
                    final_res = ev["result"]
                yield ev
            if log_trace and final_res is not None:
                self._append_trace(question, final_res)

    def ask_baseline(self, question: str) -> tuple[str, float]:
        """Call the raw LLM with zero retrieval/tools for Step 5 comparison."""
        t0 = time.perf_counter()
        resp = self.provider.chat(
            self.config.llm_model,
            self._prepare_llm_messages(
                [
                    {
                        "role": "system",
                        "content": (
                            "Answer concisely and accurately. If you do not know the answer "
                            "for certain, say you do not know."
                        ),
                    },
                    {"role": "user", "content": question},
                ],
                purpose="baseline",
            ),
            tools=None,
            temperature=self.config.temperature,
            num_ctx=self.config.num_ctx,
            think=self.config.think,
        )
        return resp.content, time.perf_counter() - t0

    def _append_trace(self, question: str, result: AgentResult) -> None:
        self.config.logs_dir.mkdir(parents=True, exist_ok=True)
        trace_path = self.config.logs_dir / "traces.jsonl"
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": result.provider,
            "mode": result.mode,
            "workspace": self.config.active_workspace,
            "model": self.config.llm_model,
            "think": self.config.think,
            "question": question,
            "tool_calls": result.tool_calls,
            "top_rerank_score": round(result.top_rerank_score, 4),
            "retrieved_sources": [
                {
                    "filename": c["filename"],
                    "page": c["page"],
                    "section": c["section"],
                    "chunk_index": c["chunk_index"],
                    "rerank_score": round(float(c["rerank_score"]), 4)
                    if "rerank_score" in c
                    else None,
                }
                for c in result.retrieved_chunks
            ],
            "answer": result.answer,
            "latency_s": round(result.latency_s, 3),
        }
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
