"""Visual PDF bounding-box highlighter for the chat Source Inspector drawer."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

import pymupdf

_CODE_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+){1,}\b")
_NUM_UNIT_RE = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?(?:\s+(?:MB|GB|TB|ms|seconds|hours|days|months|years|million))?")


def extract_highlight_phrases(excerpt: str, max_phrases: int = 8) -> list[str]:
    """Extract high-signal search phrases (codes, numbers, and 4-7 word spans) for PyMuPDF."""
    cleaned = re.sub(r"\s+", " ", (excerpt or "")).strip()
    if not cleaned:
        return []

    phrases: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        s = p.strip(" ,;.")
        key = s.lower()
        if len(s) >= 3 and key not in seen and len(phrases) < max_phrases:
            seen.add(key)
            phrases.append(s)

    for m in _CODE_RE.findall(cleaned):
        _add(m)
    for m in _NUM_UNIT_RE.findall(cleaned):
        if len(m.strip()) >= 2:
            _add(m)

    words = cleaned.split(" ")
    step = max(3, min(6, len(words) // 3 or 1))
    for i in range(0, len(words), step):
        if len(phrases) >= max_phrases:
            break
        window = " ".join(words[i : i + 5])
        if len(window) >= 12:
            _add(window)

    if not phrases:
        _add(cleaned[:64])
    return phrases[:max_phrases]


def _filter_normalized_boxes(
    fallback_boxes: list[dict[str, Any]],
    phrases: list[str],
    excerpt: str,
) -> list[dict[str, Any]]:
    """Filter normalized [0..1] page boxes by phrase/token overlap with excerpt."""
    if not fallback_boxes:
        return []
    lower_phrases = [p.lower() for p in phrases if p]
    q_tokens = {w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", excerpt or "")}
    matched: list[dict[str, Any]] = []
    for box in fallback_boxes:
        btxt = str(box.get("text") or "").lower()
        if not btxt:
            matched.append(box)
            continue
        if any(p in btxt for p in lower_phrases):
            matched.append(box)
            continue
        btokens = set(re.findall(r"[A-Za-z0-9]{3,}", btxt))
        if q_tokens and (q_tokens & btokens):
            matched.append(box)
    return matched or list(fallback_boxes[:6])


_RAPIDOCR_LOCK = threading.Lock()
_RAPIDOCR_ENGINE: Any | None = None


def get_rapidocr_engine() -> Any | None:
    """Return a cached thread-safe RapidOCR instance, or None if unavailable."""
    global _RAPIDOCR_ENGINE
    with _RAPIDOCR_LOCK:
        if _RAPIDOCR_ENGINE is not None:
            return _RAPIDOCR_ENGINE
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
        except Exception:
            return None
        try:
            _RAPIDOCR_ENGINE = RapidOCR()
        except Exception:
            return None
        return _RAPIDOCR_ENGINE


def _ocr_fallback_rects(
    page: pymupdf.Page,
    phrases: list[str],
    excerpt: str,
    *,
    dpi: int,
) -> list[pymupdf.Rect]:
    """Run CPU RapidOCR on scanned pages when no embedded text layer or stored boxes exist."""
    ocr_engine = get_rapidocr_engine()
    if ocr_engine is None:
        return []
    try:
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        res, _ = ocr_engine(pix.tobytes("png"))
    except Exception:
        return []
    if not res:
        return []

    scale = 72.0 / float(dpi or 144)
    lower_phrases = [p.lower() for p in phrases if p]
    q_tokens = {w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", excerpt or "")}
    out_rects: list[pymupdf.Rect] = []
    for item in res:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        poly, line_txt = item[0], str(item[1] or "")
        low = line_txt.lower()
        if lower_phrases or q_tokens:
            hit = any(p in low for p in lower_phrases) or bool(
                q_tokens & set(re.findall(r"[A-Za-z0-9]{3,}", low))
            )
            if not hit:
                continue
        xs = [float(pt[0]) * scale for pt in poly]
        ys = [float(pt[1]) * scale for pt in poly]
        rect = pymupdf.Rect(min(xs), min(ys), max(xs), max(ys))
        if rect.width > 0 and rect.height > 0:
            out_rects.append(rect)
    return out_rects


def render_pdf_page_with_highlights(
    pdf_path: Path,
    page_num: int,
    excerpt: str = "",
    *,
    dpi: int = 144,
    fallback_boxes: list[dict[str, Any]] | None = None,
    enable_ocr_fallback: bool = False,
) -> tuple[bytes, list[dict[str, float]]]:
    """Render a PDF page to PNG with translucent amber bounding boxes over cited phrases."""
    path = Path(pdf_path)
    if not path.exists() or path.suffix.lower() != ".pdf":
        raise FileNotFoundError(f"PDF document not found on disk: {path}")

    doc = pymupdf.open(str(path))
    try:
        if page_num < 1 or page_num > len(doc):
            raise ValueError(f"Page {page_num} out of bounds for PDF with {len(doc)} pages.")
        page = doc[page_num - 1]
        phrases = extract_highlight_phrases(excerpt)
        boxes: list[dict[str, float]] = []
        seen_rect: set[tuple[int, int, int, int]] = set()
        rects: list[pymupdf.Rect] = []

        def _record_rect(rect: pymupdf.Rect) -> None:
            sig = (
                round(rect.x0),
                round(rect.y0),
                round(rect.x1),
                round(rect.y1),
            )
            if sig in seen_rect or rect.x1 <= rect.x0 or rect.y1 <= rect.y0:
                return
            seen_rect.add(sig)
            rects.append(rect)
            boxes.append(
                {
                    "x0": round(float(rect.x0), 2),
                    "y0": round(float(rect.y0), 2),
                    "x1": round(float(rect.x1), 2),
                    "y1": round(float(rect.y1), 2),
                }
            )

        for phrase in phrases:
            for rect in page.search_for(phrase):
                _record_rect(rect)

        if not rects and fallback_boxes:
            pw = float(page.rect.width) or 1.0
            ph = float(page.rect.height) or 1.0
            for b in _filter_normalized_boxes(fallback_boxes, phrases, excerpt):
                try:
                    rect = pymupdf.Rect(
                        float(b["x0"]) * pw,
                        float(b["y0"]) * ph,
                        float(b["x1"]) * pw,
                        float(b["y1"]) * ph,
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                _record_rect(rect)

        if not rects and enable_ocr_fallback and not page.get_text("text").strip():
            for rect in _ocr_fallback_rects(page, phrases, excerpt, dpi=dpi):
                _record_rect(rect)

        if rects:
            shape = page.new_shape()
            for r in rects:
                shape.draw_rect(r)
            shape.finish(
                color=(0.9, 0.55, 0.0),
                fill=(1.0, 0.85, 0.15),
                fill_opacity=0.35,
                width=1.2,
            )
            shape.commit()

        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return pix.tobytes("png"), boxes
    finally:
        doc.close()
