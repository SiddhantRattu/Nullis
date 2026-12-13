"""CiteFix post-generation deterministic citation entailment and numeric verification."""

from __future__ import annotations

import math
import re
import threading
from pathlib import Path
from typing import Any

# Matches [filename.ext, p.3] or [filename.ext, pp.3-4] or multiple comma/semicolon citations
_CITE_TAG_RE = re.compile(r"\[([^\[\],;]+?\.[A-Za-z0-9]{2,6})\s*,\s*p{1,2}\.?\s*(\d+)(?:\s*[-–]\s*\d+)?\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])(?<!\sp\.)(?<!\spp\.)\s+|\n+")
_PROSE_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])(?<!\sp\.)(?<!\spp\.)\s+(?=[A-Z0-9\"'(])")
_CODE_FENCE_RE = re.compile(r"(```[\s\S]*?```)")
_LIST_PREFIX_RE = re.compile(r"^(\s*(?:[-*•]|\d+[.)])\s+)(.+)$")
_CODE_TOKEN_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+){1,}\b")
_NUMBER_RE = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?")
_REFUSAL_RE = re.compile(
    r"\b(?:not found in|cannot find|can't find|not mentioned|no information|"
    r"insufficient information|does not state|doesn't state|does not mention|"
    r"doesn't mention|do not have|i don't know|not in the provided|"
    r"not covered in|no evidence)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "been", "have", "has", "had", "into", "over", "under", "about", "there",
        "their", "they", "them", "which", "when", "where", "while", "also", "only",
        "such", "than", "then", "will", "would", "could", "should", "what", "who",
        "whom", "whose", "your", "our", "its", "not", "can", "may", "but", "all",
    }
)


def _norm_num(token: str) -> str:
    return token.strip().lstrip("$").rstrip("%").replace(",", "")


_GENERIC_WORDS = frozenset(
    {
        "data", "search", "model", "models", "system", "systems", "file", "files",
        "document", "documents", "security", "management", "analysis", "analytics",
        "report", "reports", "summary", "overview", "section", "table", "chart",
        "example", "examples", "using", "based", "information", "process", "processing",
        "application", "applications", "finance", "healthcare", "industry", "research",
        "approach", "approaches", "method", "methods", "feature", "features", "support",
        "local", "users", "user", "work", "workspace", "workspaces", "result", "results",
    }
)


def _content_words(text: str) -> set[str]:
    return {
        w.lower()
        for w in re.findall(r"[A-Za-z0-9]{3,}", text)
        if w.lower() not in _STOPWORDS
    }


def _count_uncited_factual_sentences(answer: str) -> int:
    """Count non-code, non-heading, non-table, non-refusal factual sentences missing citations."""
    count = 0
    for seg_idx, segment in enumerate(_CODE_FENCE_RE.split(answer or "")):
        if seg_idx % 2 == 1:
            continue
        for line in segment.splitlines():
            stripped = line.strip()
            if (
                not stripped
                or stripped.startswith("#")
                or stripped.startswith("|")
                or re.fullmatch(r"[-*_]{3,}", stripped)
            ):
                continue
            m_list = _LIST_PREFIX_RE.match(stripped)
            body = m_list.group(2) if m_list else stripped
            for sent in _PROSE_SENT_SPLIT_RE.split(body):
                s = sent.strip()
                if not s or _CITE_TAG_RE.search(s) or _REFUSAL_RE.search(s):
                    continue
                if len(_content_words(s)) >= 4:
                    count += 1
    return count


def attach_missing_citations(
    answer: str,
    sources: list[dict[str, Any]],
    *,
    reranker: Any | None = None,
    min_rerank_score: float = 0.38,
    min_overlap: float = 0.35,
) -> tuple[str, dict[str, Any]]:
    """Deterministically attach verified `[filename, p.X]` pills to uncited factual sentences.

    Preserves code fences, headings, Markdown tables, refusals, and existing citations.
    Never attaches a weak, numeric-conflicting, or code-conflicting citation.
    """
    text = answer or ""
    if not text.strip() or not sources:
        return text, {
            "attached_count": 0,
            "skipped_uncited_count": _count_uncited_factual_sentences(text) if text.strip() else 0,
            "auto_attached_claims": [],
        }

    prepared_sources: list[dict[str, Any]] = []
    for src in sources:
        if not isinstance(src, dict):
            continue
        fname = str(src.get("filename") or "").strip()
        try:
            page = int(src.get("page") or 0)
        except (TypeError, ValueError):
            page = 0
        chunk_text = str(src.get("text") or src.get("contextual_text") or "")
        if not fname or page <= 0 or not chunk_text.strip():
            continue
        low = chunk_text.lower()
        prepared_sources.append(
            {
                "filename": fname,
                "page": page,
                "text": chunk_text,
                "contextual_text": str(src.get("contextual_text") or chunk_text),
                "_low": low,
                "_tokens": set(re.findall(r"[a-z0-9]{3,}", low)),
                "_nums": {_norm_num(n) for n in _NUMBER_RE.findall(chunk_text) if _norm_num(n)},
            }
        )

    if not prepared_sources:
        return text, {
            "attached_count": 0,
            "skipped_uncited_count": _count_uncited_factual_sentences(text),
            "auto_attached_claims": [],
        }

    attached_claims: list[dict[str, Any]] = []
    skipped_uncited = 0

    def _attribute_sentence(sent: str) -> str:
        nonlocal skipped_uncited
        stripped = sent.strip()
        if not stripped or _CITE_TAG_RE.search(stripped) or _REFUSAL_RE.search(stripped):
            return sent
        words = _content_words(stripped)
        if len(words) < 4:
            return sent

        claim_codes = [c.lower() for c in _CODE_TOKEN_RE.findall(stripped)]
        claim_nums = [_norm_num(n) for n in _NUMBER_RE.findall(stripped) if _norm_num(n)]

        lexical_cands: list[tuple[float, dict[str, Any], float, bool, int]] = []
        for cand in prepared_sources:
            c_low = cand["_low"]
            c_tokens = cand["_tokens"]
            if any(code not in c_low for code in claim_codes):
                continue
            if any(num not in cand["_nums"] for num in claim_nums):
                continue
            matched_words = [w for w in words if w in c_tokens]
            matched = len(matched_words)
            distinctive_matched = sum(1 for w in matched_words if w not in _GENERIC_WORDS)
            overlap = matched / len(words)
            has_exact_anchor = bool(claim_codes or claim_nums)
            if not has_exact_anchor and distinctive_matched == 0:
                continue
            if overlap < min_overlap or (matched < 2 and not has_exact_anchor):
                continue
            lex_rank_score = (
                overlap
                + (0.15 * len(claim_codes))
                + (0.10 * len(claim_nums))
                + (0.04 * distinctive_matched)
            )
            lexical_cands.append((lex_rank_score, cand, overlap, has_exact_anchor, distinctive_matched))

        if not lexical_cands:
            skipped_uncited += 1
            return sent

        lexical_cands.sort(key=lambda item: item[0], reverse=True)
        top_cands = [item[1] for item in lexical_cands[:3]]
        overlap_by_fp: dict[tuple[str, int], tuple[float, bool, int]] = {
            (item[1]["filename"].lower(), item[1]["page"]): (item[2], item[3], item[4])
            for item in lexical_cands[:3]
        }

        chosen: dict[str, Any] | None = None
        chosen_score = 0.0
        if reranker is not None:
            try:
                ranked = reranker.rerank(query=stripped, candidates=top_cands, top_k=1)
                if ranked:
                    best = ranked[0]
                    rr_score = float(best.get("rerank_score", 0.0))
                    fp_key = (
                        str(best.get("filename") or "").strip().lower(),
                        int(best.get("page") or 0),
                    )
                    cand_ov, has_anchor, dist_m = overlap_by_fp.get(fp_key, (0.0, False, 0))
                    if (
                        rr_score >= min_rerank_score
                        and (cand_ov >= min_overlap or has_anchor)
                        and (dist_m >= 1 or has_anchor)
                    ):
                        chosen = best
                        chosen_score = rr_score
            except Exception:
                chosen = None

        if chosen is None and reranker is None:
            best_lex_score, best_cand, best_ov, has_anchor, dist_m = lexical_cands[0]
            if (
                best_ov >= max(min_overlap, 0.45)
                and (dist_m >= 1 or has_anchor)
                and (sum(1 for w in words if w in best_cand["_tokens"]) >= 2 or has_anchor)
            ):
                chosen = best_cand
                chosen_score = best_lex_score

        if chosen is None:
            skipped_uncited += 1
            return sent

        tag = f"[{chosen['filename']}, p.{chosen['page']}]"
        attached_claims.append(
            {
                "sentence": stripped[:200],
                "filename": chosen["filename"],
                "page": chosen["page"],
                "score": round(float(chosen_score), 4),
                "auto_attached": True,
            }
        )
        m_end = re.match(r"^(.*?)([.!?]+)(\s*)$", sent, re.DOTALL)
        if m_end:
            return f"{m_end.group(1)} {tag}{m_end.group(2)}{m_end.group(3)}"
        return f"{sent.rstrip()} {tag}"

    rebuilt_segments: list[str] = []
    for seg_idx, segment in enumerate(_CODE_FENCE_RE.split(text)):
        if seg_idx % 2 == 1:
            rebuilt_segments.append(segment)
            continue
        out_lines: list[str] = []
        for line in segment.splitlines(keepends=True):
            line_no_eol = line.rstrip("\r\n")
            eol = line[len(line_no_eol) :]
            stripped = line_no_eol.strip()
            if (
                not stripped
                or stripped.startswith("#")
                or stripped.startswith("|")
                or re.fullmatch(r"[-*_]{3,}", stripped)
            ):
                out_lines.append(line)
                continue
            lead_ws = line_no_eol[: len(line_no_eol) - len(line_no_eol.lstrip())]
            m_list = _LIST_PREFIX_RE.match(line_no_eol)
            if m_list:
                prefix, body = m_list.group(1), m_list.group(2)
            else:
                prefix, body = lead_ws, line_no_eol.lstrip()
            parts = _PROSE_SENT_SPLIT_RE.split(body)
            new_body = " ".join(_attribute_sentence(p) for p in parts)
            out_lines.append(f"{prefix}{new_body}{eol}")
        rebuilt_segments.append("".join(out_lines))

    return "".join(rebuilt_segments), {
        "attached_count": len(attached_claims),
        "skipped_uncited_count": skipped_uncited,
        "auto_attached_claims": attached_claims,
    }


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
            "rubric": {
                "format_valid_count": 0,
                "retrieval_join_count": 0,
                "retrieval_join_rate": 1.0,
                "entailment_support_rate": 1.0,
                "uncited_factual_count": _count_uncited_factual_sentences(text) if text else 0,
            },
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
    support_rate = round(supported_count / total, 4) if total else 1.0
    join_count = sum(1 for item in results if item["status"] != "missing_source")
    join_rate = round(join_count / total, 4) if total else 1.0
    return {
        "total_citations": total,
        "supported_count": supported_count,
        "unsupported_count": unsupported,
        "support_rate": support_rate,
        "claims": results,
        "rubric": {
            "format_valid_count": total,
            "retrieval_join_count": join_count,
            "retrieval_join_rate": join_rate,
            "entailment_support_rate": support_rate,
            "uncited_factual_count": _count_uncited_factual_sentences(text),
        },
    }


def _median(vals: list[float]) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def calibrate_trust_score(
    sources: list[dict[str, Any]],
    citation_verification: dict[str, Any] | None = None,
    *,
    logprobs: list[dict[str, Any]] | None = None,
    min_rerank_score: float = 0.25,
    calibration_alpha: float = 0.15,
    neural_spans: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fuse retrieval margin, token logprob confidence, CiteFix, and span flags into a conformal trust tier."""
    scores: list[float] = []
    for src in sources or []:
        raw = src.get("rerank_score")
        if raw is None:
            raw = src.get("dense_score")
        if raw is not None:
            try:
                scores.append(max(0.0, min(1.0, float(raw))))
            except (TypeError, ValueError):
                pass
    scores.sort(reverse=True)
    top1 = scores[0] if scores else 0.0
    margin = max(0.0, top1 - _median(scores[1:5])) if len(scores) >= 2 else 0.0

    cv = citation_verification or {}
    cite_total = int(cv.get("total_citations") or 0)
    unsupported_count = int(cv.get("unsupported_count") or 0)
    support_rate = float(cv.get("support_rate", 1.0 if cite_total == 0 else 0.0))

    token_probs: list[float] = []
    for entry in logprobs or []:
        if not isinstance(entry, dict):
            continue
        lp = entry.get("logprob")
        if lp is None and isinstance(entry.get("top_logprobs"), list) and entry["top_logprobs"]:
            lp = entry["top_logprobs"][0].get("logprob")
        if lp is not None:
            try:
                clamped = max(-10.0, min(0.0, float(lp)))
                token_probs.append(math.exp(clamped))
            except (TypeError, ValueError):
                pass
    token_conf = (sum(token_probs) / len(token_probs)) if token_probs else None
    neural_unsupported = len(neural_spans) if neural_spans else 0

    # Weighted single-pass conformal fusion
    ret_component = min(1.0, 0.75 * top1 + 0.25 * min(1.0, margin * 2.0))
    cite_component = support_rate if cite_total > 0 else 0.85
    if neural_unsupported > 0:
        cite_component = max(0.0, cite_component - min(0.5, 0.2 * neural_unsupported))
    if token_conf is not None:
        fused = 0.45 * ret_component + 0.35 * cite_component + 0.20 * token_conf
    else:
        fused = 0.55 * ret_component + 0.45 * cite_component
    fused = max(0.0, min(1.0, fused))

    ship_cutoff = max(0.55, 1.0 - float(calibration_alpha) - 0.15)
    min_top1_ship = max(float(min_rerank_score) + 0.15, 0.50)

    if not sources or top1 < float(min_rerank_score) or (cite_total > 0 and support_rate < 0.5) or fused < 0.45:
        tier = "abstain"
        action = "abstain"
        summary = "Low grounding evidence; verify or refrain before relying on this answer."
    elif (
        top1 >= min_top1_ship
        and unsupported_count == 0
        and neural_unsupported == 0
        and (token_conf is None or token_conf >= 0.65)
        and fused >= ship_cutoff
    ):
        tier = "verified"
        action = "ship"
        summary = "High retrieval decisiveness and all citations grounded."
    else:
        tier = "verify"
        action = "escalate"
        summary = "Moderate confidence; inspect cited pages before finalizing."

    return {
        "tier": tier,
        "score": round(fused, 4),
        "recommended_action": action,
        "summary": summary,
        "signals": {
            "top1_rerank": round(top1, 4),
            "rerank_margin": round(margin, 4),
            "citefix_support_rate": round(support_rate, 4),
            "total_citations": cite_total,
            "unsupported_citations": unsupported_count,
            "token_confidence": round(token_conf, 4) if token_conf is not None else None,
            "neural_unsupported_spans": neural_unsupported,
        },
    }


def _extract_flagged_spans_from_probs(
    offsets: list[tuple[int, int]],
    probs: list[float],
    answer: str,
    *,
    answer_start_char: int = 0,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Group consecutive unsupported token offsets within answer text into character spans."""
    spans: list[dict[str, Any]] = []
    ans_len = len(answer)
    if ans_len == 0:
        return spans

    cur_start: int | None = None
    cur_end: int | None = None
    cur_scores: list[float] = []

    def _flush() -> None:
        nonlocal cur_start, cur_end, cur_scores
        if cur_start is not None and cur_end is not None and cur_end > cur_start:
            snippet = answer[cur_start:cur_end].strip()
            if snippet:
                spans.append(
                    {
                        "start": cur_start,
                        "end": cur_end,
                        "text": snippet,
                        "score": round(sum(cur_scores) / len(cur_scores), 4),
                    }
                )
        cur_start = None
        cur_end = None
        cur_scores = []

    for (raw_s, raw_e), prob in zip(offsets, probs):
        if raw_e <= raw_s or raw_e <= answer_start_char:
            continue
        rel_s = max(0, int(raw_s) - int(answer_start_char))
        rel_e = min(ans_len, int(raw_e) - int(answer_start_char))
        if rel_e <= rel_s:
            continue
        if float(prob) >= float(threshold):
            if cur_start is None:
                cur_start = rel_s
                cur_end = rel_e
                cur_scores = [float(prob)]
            elif cur_end is not None and rel_s <= cur_end + 2:
                cur_end = max(cur_end, rel_e)
                cur_scores.append(float(prob))
            else:
                _flush()
                cur_start = rel_s
                cur_end = rel_e
                cur_scores = [float(prob)]
        else:
            _flush()
    _flush()
    return spans


class NeuralSpanVerifier:
    """Opt-in CPU ONNX token-classification verifier for unsupported answer spans."""

    DEFAULT_MODEL = "KRLabsOrg/lettucedect-base-modernbert-en-v1"

    def __init__(self, model_id: str = DEFAULT_MODEL) -> None:
        self.model_id = str(model_id or self.DEFAULT_MODEL).strip()
        self._lock = threading.Lock()
        self._session: Any | None = None
        self._tokenizer: Any | None = None
        self._input_names: set[str] = set()

    def _ensure_session(self, *, allow_download: bool = False) -> tuple[Any, Any]:
        if self._session is not None and self._tokenizer is not None:
            return self._session, self._tokenizer

        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return self._session, self._tokenizer

            import numpy as np
            import onnxruntime as ort
            from huggingface_hub import HfApi, hf_hub_download
            from tokenizers import Tokenizer

            del np
            local_only = not bool(allow_download)
            candidates = (
                "onnx/model_int8.onnx",
                "onnx/model_quantized.onnx",
                "onnx/model_quint8_avx2.onnx",
                "onnx/model.onnx",
                "model_int8.onnx",
                "model.onnx",
            )
            onnx_file = "onnx/model_int8.onnx"
            if allow_download:
                try:
                    files = HfApi().list_repo_files(self.model_id)
                    for cand in candidates:
                        if cand in files:
                            onnx_file = cand
                            break
                except Exception:
                    pass
                model_path = hf_hub_download(
                    repo_id=self.model_id,
                    filename=onnx_file,
                    local_files_only=local_only,
                )
            else:
                model_path = None
                for cand in candidates:
                    try:
                        model_path = hf_hub_download(
                            repo_id=self.model_id,
                            filename=cand,
                            local_files_only=True,
                        )
                        onnx_file = cand
                        break
                    except Exception:
                        continue
                if model_path is None:
                    model_path = hf_hub_download(
                        repo_id=self.model_id,
                        filename=onnx_file,
                        local_files_only=True,
                    )

            tok_path = hf_hub_download(
                repo_id=self.model_id,
                filename="tokenizer.json",
                local_files_only=local_only,
            )
            tokenizer = Tokenizer.from_file(str(Path(tok_path)))
            tokenizer.enable_truncation(max_length=2048)

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                str(Path(model_path)),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_names = {inp.name for inp in session.get_inputs()}
            self._tokenizer = tokenizer
            self._session = session
            return session, tokenizer

    def verify_spans(
        self,
        context: str,
        answer: str,
        *,
        threshold: float = 0.5,
        allow_download: bool = False,
    ) -> dict[str, Any]:
        """Run CPU ONNX span classification if cached/allowed; gracefully skip otherwise."""
        clean_ans = (answer or "").strip()
        clean_ctx = (context or "").strip()
        if not clean_ans or not clean_ctx:
            return {
                "enabled": True,
                "model": self.model_id,
                "flagged_spans": [],
                "unsupported_count": 0,
            }

        try:
            session, tokenizer = self._ensure_session(allow_download=allow_download)
        except Exception as exc:
            return {
                "enabled": False,
                "model": self.model_id,
                "flagged_spans": [],
                "unsupported_count": 0,
                "reason": str(exc),
            }

        import numpy as np

        prefix = f"Context:\n{clean_ctx}\n\nAnswer:\n"
        combined = prefix + clean_ans
        enc = tokenizer.encode(combined)
        feed: dict[str, np.ndarray] = {}
        if "input_ids" in self._input_names:
            feed["input_ids"] = np.asarray([enc.ids], dtype=np.int64)
        if "attention_mask" in self._input_names:
            feed["attention_mask"] = np.asarray([enc.attention_mask], dtype=np.int64)
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.asarray([enc.type_ids], dtype=np.int64)

        outputs = session.run(None, feed)
        logits = np.asarray(outputs[0], dtype=np.float64)[0]  # (seq_len, C)
        if logits.ndim == 2 and logits.shape[1] >= 2:
            shifted = logits - np.max(logits, axis=-1, keepdims=True)
            exps = np.exp(shifted)
            probs = (exps[:, 1] / np.sum(exps, axis=-1)).tolist()
        else:
            probs = (1.0 / (1.0 + np.exp(-np.clip(logits.reshape(-1), -50.0, 50.0)))).tolist()

        flagged = _extract_flagged_spans_from_probs(
            list(enc.offsets),
            probs,
            clean_ans,
            answer_start_char=len(prefix),
            threshold=threshold,
        )
        return {
            "enabled": True,
            "model": self.model_id,
            "flagged_spans": flagged,
            "unsupported_count": len(flagged),
        }


_SPAN_VERIFIERS_LOCK = threading.Lock()
_SPAN_VERIFIERS: dict[str, NeuralSpanVerifier] = {}


def get_neural_span_verifier(model_id: str | None = None) -> NeuralSpanVerifier:
    """Return a cached thread-safe NeuralSpanVerifier instance per model_id."""
    key = (model_id or NeuralSpanVerifier.DEFAULT_MODEL).strip() or NeuralSpanVerifier.DEFAULT_MODEL
    with _SPAN_VERIFIERS_LOCK:
        inst = _SPAN_VERIFIERS.get(key)
        if inst is None:
            inst = NeuralSpanVerifier(model_id=key)
            _SPAN_VERIFIERS[key] = inst
        return inst
