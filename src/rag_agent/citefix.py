"""CiteFix post-generation deterministic citation entailment and numeric verification."""

from __future__ import annotations

import re
from typing import Any

# Matches [filename.ext, p.3] or [filename.ext, pp.3-4] or multiple comma/semicolon citations
_CITE_TAG_RE = re.compile(r"\[([^\[\],;]+?\.[A-Za-z0-9]{2,6})\s*,\s*p{1,2}\.?\s*(\d+)(?:\s*[-–]\s*\d+)?\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CODE_TOKEN_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+){1,}\b")
_NUMBER_RE = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?")


def _norm_num(token: str) -> str:
    return token.strip().lstrip("$").rstrip("%").replace(",", "")


def verify_citations(
    answer: str,
    sources: list[dict[str, Any]],
    *,
    reranker: Any | None = None,
    min_score: float = 0.2,
) -> dict[str, Any]:
    """Verify each inline `[filename, p.X]` claim against cited source text & numbers/codes."""
    text = (answer or "").strip()
    if not text or not sources:
        return {
            "total_citations": 0,
            "supported_count": 0,
            "unsupported_count": 0,
            "support_rate": 1.0,
            "claims": [],
        }

    # Index sources by normalized (filename_lower, page) and fallback filename_lower
    by_file_page: dict[tuple[str, int], list[dict[str, Any]]] = {}
    by_file: dict[str, list[dict[str, Any]]] = {}
    for src in sources:
        fname = str(src.get("filename") or "").strip().lower()
        try:
            pg = int(src.get("page") or 0)
        except (TypeError, ValueError):
            pg = 0
        if fname:
            by_file_page.setdefault((fname, pg), []).append(src)
            by_file.setdefault(fname, []).append(src)

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    raw_claims: list[dict[str, Any]] = []
    rerank_pairs: list[tuple[int, str, list[dict[str, Any]]]] = []

    for sent in sentences:
        matches = list(_CITE_TAG_RE.finditer(sent))
        if not matches:
            continue
        claim_text = _CITE_TAG_RE.sub("", sent).strip(" ,;.")
        for m in matches:
            fname = m.group(1).strip()
            page = int(m.group(2))
            matched = by_file_page.get((fname.lower(), page)) or []
            idx = len(raw_claims)
            raw_claims.append(
                {
                    "sentence": claim_text or sent,
                    "filename": fname,
                    "page": page,
                    "found_source": bool(matched),
                    "matched": matched,
                }
            )
            if matched and reranker is not None:
                rerank_pairs.append((idx, claim_text or sent, matched))

    rerank_scores: dict[int, float] = {}
    if reranker is not None and rerank_pairs:
        for idx, claim_s, cand_list in rerank_pairs:
            try:
                ranked = reranker.rerank(
                    query=claim_s,
                    candidates=cand_list,
                    top_k=1,
                )
                if ranked and ranked[0].get("rerank_score") is not None:
                    rerank_scores[idx] = float(ranked[0]["rerank_score"])
            except Exception:
                pass

    results: list[dict[str, Any]] = []
    supported_count = 0
    for idx, item in enumerate(raw_claims):
        matched_chunks: list[dict[str, Any]] = item["matched"]
        if not matched_chunks:
            results.append(
                {
                    "filename": item["filename"],
                    "page": item["page"],
                    "sentence": item["sentence"],
                    "score": 0.0,
                    "status": "missing_source",
                    "supported": False,
                    "reason": "Cited file/page was not among the retrieved sources.",
                }
            )
            continue

        excerpt = "\n\n".join(
            str(src.get("text") or src.get("contextual_text") or "")
            for src in matched_chunks
        )
        excerpt_low = excerpt.lower()

        # Check compound error/config codes (e.g., ERR-ING-429)
        claim_codes = _CODE_TOKEN_RE.findall(item["sentence"])
        missing_codes = [c for c in claim_codes if c.lower() not in excerpt_low]

        # Check numeric fidelity against cited excerpt + normalized number set
        excerpt_nums = {_norm_num(n) for n in _NUMBER_RE.findall(excerpt)}
        claim_nums = [
            _norm_num(n)
            for n in _NUMBER_RE.findall(item["sentence"])
            if _norm_num(n)
        ]
        unmatched_nums = [n for n in claim_nums if n not in excerpt_nums]

        # Compute lexical + optional cross-encoder score
        claim_words = {
            w.lower()
            for w in re.findall(r"[A-Za-z0-9]{3,}", item["sentence"])
            if w.lower() not in {"the", "and", "for", "with", "that", "this", "from", "are", "was"}
        }
        overlap = (
            sum(1 for w in claim_words if w in excerpt_low) / len(claim_words)
            if claim_words
            else 1.0
        )
        score = rerank_scores.get(idx, round(overlap, 4))

        if missing_codes:
            supported = False
            status = "weak"
            reason = f"Cited code(s) {missing_codes} absent from [{item['filename']}, p.{item['page']}]."
        elif unmatched_nums:
            supported = False
            status = "weak"
            reason = f"Numeric value(s) {unmatched_nums} not grounded in [{item['filename']}, p.{item['page']}]."
        elif score < min_score and overlap < 0.25:
            supported = False
            status = "weak"
            reason = f"Low entailment score ({score:.2f}) against cited passage."
        else:
            supported = True
            status = "supported"
            reason = "Claim grounded in cited passage."
            supported_count += 1

        results.append(
            {
                "filename": item["filename"],
                "page": item["page"],
                "sentence": item["sentence"][:240],
                "score": round(float(score), 4),
                "status": status,
                "supported": supported,
                "reason": reason,
            }
        )

    total = len(results)
    unsupported = total - supported_count
    return {
        "total_citations": total,
        "supported_count": supported_count,
        "unsupported_count": unsupported,
        "support_rate": round(supported_count / total, 4) if total else 1.0,
        "claims": results,
    }
