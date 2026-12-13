"""Structured batch extraction across multiple indexed documents into JSON and CSV."""

from __future__ import annotations

import csv
import inspect
import io
import json
import re
from typing import Any

from rag_agent.config import RagConfig
from rag_agent.plugins import run_before_llm_request
from rag_agent.providers.base import LLMProvider
from rag_agent.store import HybridStore

_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")


def _parse_json_object(raw: str, fields: list[str]) -> dict[str, Any]:
    text = raw.strip()
    parsed: dict[str, Any] = {}
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            parsed = obj
    except json.JSONDecodeError:
        match = _JSON_BLOCK_RE.search(text)
        if match:
            try:
                obj = json.loads(match.group(0))
                if isinstance(obj, dict):
                    parsed = obj
            except json.JSONDecodeError:
                parsed = {}

    normalized: dict[str, Any] = {}
    for f in fields:
        val = parsed.get(f, "Not found")
        if val is None or (isinstance(val, str) and not val.strip()):
            val = "Not found"
        normalized[f] = val
    pages = parsed.get("_pages") or []
    normalized["_pages"] = pages if isinstance(pages, list) else [pages]
    return normalized


def _get_doc_chunks(
    store: HybridStore,
    embedder: Any,
    reranker: Any,
    doc_id: str,
    query: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    all_doc_chunks = store.conn.execute(
        """
        SELECT row_idx, doc_id, filename, page, section, chunk_index, text, contextual_text
        FROM chunks
        WHERE doc_id = ? AND archived = 0
        ORDER BY chunk_index ASC
        """,
        (doc_id,),
    ).fetchall()
    doc_chunks = [dict(r) for r in all_doc_chunks]
    if not doc_chunks:
        return []
    if len(doc_chunks) <= top_k:
        return doc_chunks

    q_vec = embedder.embed_query(query)
    dense_all = store.dense_search(q_vec, top_k=min(50, store.total_chunks()))
    filtered = [c for c in dense_all if c["doc_id"] == doc_id]
    if not filtered:
        filtered = doc_chunks[:top_k]
    return reranker.rerank(query=query, candidates=filtered, top_k=top_k)


_SIGNED_NUMBER_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?%?$")


def _neutralize_csv_cell(val: Any) -> Any:
    """Prefix spreadsheet-formula triggers with a single quote unless plain signed numeric."""
    if not isinstance(val, str):
        return val
    if val and val[0] in ("=", "+", "-", "@", "\t", "\r"):
        if val[0] in ("+", "-") and _SIGNED_NUMBER_RE.fullmatch(val.strip()):
            return val
        return "'" + val
    return val


def _build_extract_response_format(fields: list[str]) -> dict[str, Any]:
    """Build reasoning-first LLGuidance JSON Schema putting _rationale before extracted fields."""
    props: dict[str, Any] = {"_rationale": {"type": "string"}}
    for f in fields:
        props[f] = {"type": "string"}
    props["_pages"] = {"type": "array", "items": {"type": "integer"}}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "batch_extract_row",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": props,
                "required": ["_rationale", *fields, "_pages"],
                "additionalProperties": False,
            },
        },
    }


def _provider_supported_chat_kwargs(provider: LLMProvider) -> set[str]:
    fn = getattr(provider, "chat", None)
    if fn is None:
        return set()
    try:
        return set(inspect.signature(fn).parameters.keys())
    except (TypeError, ValueError):
        return set()


_RESERVED_EXTRACT_FIELDS = {"doc_id", "filename", "evidence_pages", "_rationale", "_pages"}


def batch_extract(
    store: HybridStore,
    embedder: Any,
    reranker: Any,
    provider: LLMProvider,
    config: RagConfig,
    *,
    fields: list[str],
    instructions: str = "",
    doc_ids: list[str] | None = None,
    max_docs: int | None = None,
) -> dict[str, Any]:
    """Extract structured fields across indexed documents into rows and CSV."""
    clean_fields: list[str] = []
    seen_fields_lower: set[str] = set()
    reserved_hits: list[str] = []
    for raw_field in fields:
        f = str(raw_field).strip()
        if not f:
            continue
        low = f.lower()
        if low in _RESERVED_EXTRACT_FIELDS:
            if f not in reserved_hits:
                reserved_hits.append(f)
            continue
        if low in seen_fields_lower:
            continue
        seen_fields_lower.add(low)
        clean_fields.append(f)
    if reserved_hits:
        raise ValueError(
            f"Reserved extraction field name(s) not allowed: {', '.join(sorted(reserved_hits))}"
        )
    if not clean_fields:
        raise ValueError("At least one field must be specified for extraction.")

    store.validate_embed_compatibility(config.embed_model)
    docs = store.list_documents()
    if doc_ids is not None:
        wanted = {str(d).strip() for d in doc_ids if str(d).strip()}
        docs = [d for d in docs if d["doc_id"] in wanted]
    total_docs = len(docs)
    limit_applied = False
    if max_docs is not None and max_docs > 0 and len(docs) > max_docs:
        docs = docs[:max_docs]
        limit_applied = True

    query = f"Extract {', '.join(clean_fields)}. {instructions}".strip()
    response_format = _build_extract_response_format(clean_fields)
    supported_kwargs = _provider_supported_chat_kwargs(provider)
    extra_chat_kwargs: dict[str, Any] = {}
    if "cache_prompt" in supported_kwargs:
        extra_chat_kwargs["cache_prompt"] = True
    if "response_format" in supported_kwargs:
        extra_chat_kwargs["response_format"] = response_format
    if "spec_type" in supported_kwargs:
        extra_chat_kwargs["spec_type"] = "ngram-mod"

    rows: list[dict[str, Any]] = []

    for d in docs:
        chunks = _get_doc_chunks(
            store, embedder, reranker, d["doc_id"], query, top_k=5
        )
        excerpts = "\n\n---\n\n".join(
            f"[Page {c['page']} | {c['section']}]\n{c['text']}" for c in chunks
        )
        prompt = (
            f"Extract the following fields from the document excerpts for '{d['filename']}':\n"
            f"Fields: {json.dumps(clean_fields)}\n"
            + (f"Extra instructions: {instructions}\n" if instructions else "")
            + 'Return ONLY a valid JSON object containing "_rationale" (1-sentence reason first), '
            + 'those exact field names, and "_pages" (integer page numbers). Use "Not found" if absent.\n\n'
            f"Excerpts:\n{excerpts}"
        )
        safe_msgs, hook_meta = run_before_llm_request(
            [
                {
                    "role": "system",
                    "content": "You are a precise structured data extractor. Return valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            {
                "license_key": config.license_key,
                "config_file": str(config.config_file),
                "provider": config.provider,
                "model": config.llm_model,
                "workspace": config.active_workspace,
            },
        )
        resp = provider.chat(
            config.llm_model,
            safe_msgs,
            tools=None,
            temperature=0.05,
            num_ctx=config.num_ctx,
            think=False,
            **extra_chat_kwargs,
        )
        raw_content = resp.content
        vault = hook_meta.get("vault") if isinstance(hook_meta, dict) else None
        restore_fn = getattr(vault, "restore", None)
        if callable(restore_fn) and raw_content:
            restored = restore_fn(raw_content)
            if isinstance(restored, dict) and restored.get("ok") and "text" in restored:
                raw_content = str(restored["text"])
        parsed = _parse_json_object(raw_content, clean_fields)
        row: dict[str, Any] = {
            "doc_id": d["doc_id"],
            "filename": d["filename"],
        }
        for f in clean_fields:
            val = parsed[f]
            if isinstance(val, (list, dict)):
                val = json.dumps(val, ensure_ascii=False)
            row[f] = str(val)
        pages_used = parsed.get("_pages") or sorted({int(c["page"]) for c in chunks})
        row["evidence_pages"] = ", ".join(str(p) for p in pages_used)
        rows.append(row)

    csv_buf = io.StringIO()
    col_names = ["doc_id", "filename", *clean_fields, "evidence_pages"]
    writer = csv.DictWriter(csv_buf, fieldnames=col_names)
    writer.writeheader()
    writer.writerows(
        {k: _neutralize_csv_cell(v) for k, v in r.items()} for r in rows
    )

    return {
        "fields": clean_fields,
        "rows": rows,
        "csv_text": csv_buf.getvalue(),
        "total_docs": total_docs,
        "extracted_docs": len(rows),
        "community_limit_applied": limit_applied,
        "max_docs_limit": max_docs,
    }
