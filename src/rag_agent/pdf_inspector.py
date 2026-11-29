"""Visual PDF bounding-box highlighter for the chat Source Inspector drawer."""

from __future__ import annotations

import re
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


def render_pdf_page_with_highlights(
    pdf_path: Path,
    page_num: int,
    excerpt: str = "",
    *,
    dpi: int = 144,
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

        for phrase in phrases:
            for rect in page.search_for(phrase):
                sig = (
                    round(rect.x0),
                    round(rect.y0),
                    round(rect.x1),
                    round(rect.y1),
                )
                if sig in seen_rect:
                    continue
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
