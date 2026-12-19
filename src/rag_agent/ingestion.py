"""Structure-aware multi-format parsing, vision/OCR, contextual chunking, and sync."""

from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.util
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

import numpy as np
import pymupdf
import pymupdf4llm

from rag_agent.plugins import run_before_llm_request

if TYPE_CHECKING:
    from rag_agent.config import RagConfig
    from rag_agent.embeddings import OllamaEmbedder
    from rag_agent.providers.base import LLMProvider
    from rag_agent.store import HybridStore

_LOC_QUAD_RE = re.compile(r"<loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)>")


def extract_doctags_boxes(raw: str) -> list[dict[str, Any]]:
    """Extract normalized [0..1] bounding boxes from DocTags 0-500 <loc_...> quads."""
    if not raw or "<loc_" not in raw:
        return []
    boxes: list[dict[str, Any]] = []
    seen: set[tuple[float, float, float, float]] = set()
    for match in _LOC_QUAD_RE.finditer(raw):
        coords = [int(match.group(i)) / 500.0 for i in range(1, 5)]
        x0, y0, x1, y1 = [max(0.0, min(1.0, round(c, 4))) for c in coords]
        if x1 <= x0 or y1 <= y0:
            continue
        sig = (x0, y0, x1, y1)
        if sig in seen:
            continue
        seen.add(sig)
        tail = raw[match.end() : match.end() + 240]
        next_loc = tail.find("<loc_")
        if next_loc != -1:
            tail = tail[:next_loc]
        snippet = re.sub(r"<[^>]+>", " ", tail)
        snippet = re.sub(r"\s+", " ", snippet).strip()[:160]
        boxes.append(
            {
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "text": snippet,
                "source": "doctags",
            }
        )
    return boxes


def _extract_pdf_boxes_by_page(
    pdf_path: Path,
    max_boxes_per_page: int = 24,
) -> dict[int, list[dict[str, Any]]]:
    """Extract normalized [0..1] text-block bounding boxes per 1-based PDF page."""
    by_page: dict[int, list[dict[str, Any]]] = {}
    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception:
        return by_page
    try:
        for page_num in range(1, len(doc) + 1):
            page = doc[page_num - 1]
            rect = page.rect
            pw = float(rect.width) or 1.0
            ph = float(rect.height) or 1.0
            page_boxes: list[dict[str, Any]] = []
            for blk in page.get_text("blocks") or []:
                if len(blk) < 5:
                    continue
                bx0, by0, bx1, by1, btext = blk[0], blk[1], blk[2], blk[3], blk[4]
                if not isinstance(btext, str) or not btext.strip():
                    continue
                nx0 = max(0.0, min(1.0, round(float(bx0) / pw, 4)))
                ny0 = max(0.0, min(1.0, round(float(by0) / ph, 4)))
                nx1 = max(0.0, min(1.0, round(float(bx1) / pw, 4)))
                ny1 = max(0.0, min(1.0, round(float(by1) / ph, 4)))
                if nx1 <= nx0 or ny1 <= ny0:
                    continue
                snippet = re.sub(r"\s+", " ", btext).strip()[:120]
                page_boxes.append(
                    {
                        "x0": nx0,
                        "y0": ny0,
                        "x1": nx1,
                        "y1": ny1,
                        "text": snippet,
                        "source": "pymupdf",
                    }
                )
                if len(page_boxes) >= max_boxes_per_page:
                    break
            if page_boxes:
                by_page[page_num] = page_boxes
    finally:
        doc.close()
    return by_page


def _match_chunk_boxes(
    chunk_text: str,
    page_boxes: list[dict[str, Any]] | None,
    max_boxes: int = 8,
) -> str:
    """Match page bounding boxes to chunk text and return compact JSON (or '')."""
    if not page_boxes:
        return ""
    chunk_words = {
        w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", chunk_text or "")
    }
    scored: list[tuple[int, dict[str, Any]]] = []
    for box in page_boxes:
        btxt = str(box.get("text") or "")
        bwords = {w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", btxt)}
        overlap = len(chunk_words & bwords) if (chunk_words and bwords) else 0
        if overlap > 0:
            scored.append((overlap, box))
    if scored:
        scored.sort(key=lambda pair: pair[0], reverse=True)
        chosen = [b for _, b in scored[:max_boxes]]
    else:
        chosen = list(page_boxes[: min(4, max_boxes)])
    return json.dumps(chosen, ensure_ascii=False)

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".md",
    ".txt",
    ".docx",
    ".pptx",
    ".xlsx",
    ".xlsm",
    ".csv",
    ".tsv",
    ".geojson",
    ".json",
    ".xml",
    ".cdl",
    ".r",
}
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_MD_TABLE_SEP_RE = re.compile(r"^\|(?:\s*:?-{3,}:?\s*\|)+$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

OCR_PRESETS: dict[str, dict[str, str]] = {
    "rapidocr": {
        "engine": "rapidocr",
        "model": "rapidocr-onnxruntime",
        "label": "RapidOCR (CPU · Zero VRAM)",
        "postprocess": "none",
        "prompt": "",
    },
    "ibm/granite-docling:258m": {
        "engine": "ollama",
        "model": "ibm/granite-docling:258m",
        "label": "Granite Docling 258M (Layout & Complex Tables)",
        "postprocess": "doctags",
        "prompt": "Convert this page to docling.",
    },
    "glm-ocr": {
        "engine": "ollama",
        "model": "glm-ocr",
        "label": "GLM-OCR (Invoices, Forms & Tables)",
        "postprocess": "markdown",
        "prompt": (
            "Extract all text, key-value fields, and tables from this page into clean "
            "GitHub-flavored Markdown tables using | delimiters. Preserve every number, "
            "date, code, and label verbatim."
        ),
    },
}


def resolve_ocr_preset(ocr_engine: str, ocr_model: str) -> dict[str, str]:
    """Resolve configured OCR engine + model to a structured OCR preset."""
    engine = ocr_engine.strip().lower()
    if engine == "rapidocr":
        return dict(OCR_PRESETS["rapidocr"])

    cleaned = ocr_model.strip() or "ibm/granite-docling:258m"
    if cleaned in OCR_PRESETS:
        return dict(OCR_PRESETS[cleaned])

    low = cleaned.lower()
    if "granite-docling" in low:
        preset = dict(OCR_PRESETS["ibm/granite-docling:258m"])
        preset["model"] = cleaned
        return preset
    if "glm-ocr" in low:
        preset = dict(OCR_PRESETS["glm-ocr"])
        preset["model"] = cleaned
        return preset

    return {
        "engine": "ollama",
        "model": cleaned,
        "label": f"Ollama OCR ({cleaned})",
        "postprocess": "markdown",
        "prompt": OCR_PRESETS["glm-ocr"]["prompt"],
    }


def doctags_to_markdown(raw: str) -> str:
    """Convert DocTags XML/OTSL output from granite-docling into clean Markdown."""
    if not any(
        marker in raw
        for marker in ("<doctag>", "<otsl>", "<fcel>", "<ched>", "<section_header", "<title>")
    ):
        return raw.strip()

    cleaned = re.sub(r"<loc_\d+>", "", raw)

    def _convert_otsl(match: re.Match[str]) -> str:
        body = match.group(1)
        rows: list[list[str]] = []
        for row_raw in body.split("<nl>"):
            cells = [
                re.sub(r"\s+", " ", val).strip()
                for val in re.findall(r"<(?:ched|rhed|fcel|ecel)>\s*([^<]*)", row_raw)
            ]
            if any(c != "" for c in cells) or "<ecel>" in row_raw:
                rows.append(cells)
        md_tbl = _rows_to_markdown_table(rows)
        return f"\n\n{md_tbl}\n\n" if md_tbl else "\n"

    cleaned = re.sub(r"<otsl>(.*?)</otsl>", _convert_otsl, cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"<title>(.*?)</title>", r"\n# \1\n\n", cleaned, flags=re.DOTALL)
    cleaned = re.sub(
        r"<section_header_level_1>(.*?)</section_header_level_1>",
        r"\n# \1\n\n",
        cleaned,
        flags=re.DOTALL,
    )
    cleaned = re.sub(
        r"<section_header_level_2>(.*?)</section_header_level_2>",
        r"\n## \1\n\n",
        cleaned,
        flags=re.DOTALL,
    )
    cleaned = re.sub(
        r"<section_header_level_3>(.*?)</section_header_level_3>",
        r"\n### \1\n\n",
        cleaned,
        flags=re.DOTALL,
    )
    cleaned = re.sub(
        r"<section_header>(.*?)</section_header>",
        r"\n## \1\n\n",
        cleaned,
        flags=re.DOTALL,
    )
    cleaned = re.sub(r"<list_item>(.*?)</list_item>", r"\n- \1", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"</?(?:doctag|text|caption|page_header|page_footer|otsl|nl)>", "\n", cleaned)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


@dataclass
class DocumentMeta:
    doc_id: str
    filename: str
    path: str
    sha256: str
    page_count: int
    chunk_count: int
    indexed_at: str


@dataclass
class ChunkRecord:
    doc_id: str
    filename: str
    page: int
    section: str
    chunk_index: int
    text: str
    contextual_text: str
    bbox_json: str = ""


@dataclass
class SyncResult:
    indexed: int
    skipped: int
    deleted: int
    empty: int
    total_chunks: int
    ocr_warning: str | None = None
    pages_indexed: int = 0
    pages_skipped: int = 0
    failed: list[dict[str, str]] = field(default_factory=list)


def ocr_available() -> bool:
    """Return True if RapidOCR is installed for scanned PDF OCR."""
    return (
        importlib.util.find_spec("rapidocr_onnxruntime") is not None
        or importlib.util.find_spec("rapidocr") is not None
    )


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def compute_page_sha256(
    page_text: str,
    *,
    section_prefix: str = "Overview",
    chunk_size_chars: int = 1600,
    chunk_overlap_chars: int = 240,
    enable_contextual_summaries: bool = False,
) -> str:
    """Compute a deterministic SHA-256 digest for one normalized page and its chunking context."""
    payload = (
        f"sec={section_prefix}|sz={chunk_size_chars}|ov={chunk_overlap_chars}"
        f"|ctx={int(enable_contextual_summaries)}\n{page_text}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_ignored_filename(name: str) -> bool:
    return name.startswith("~$") or name.startswith(".") or name.lower().endswith(".tmp")


def discover_files(target: Path) -> list[Path]:
    """Recursively discover supported documents under target, skipping symlinks outside root."""
    if target.is_symlink():
        return []
    if target.is_file():
        if _is_ignored_filename(target.name):
            return []
        return [target] if target.suffix.lower() in SUPPORTED_EXTENSIONS else []
    if not target.exists():
        return []
    try:
        root_resolved = target.resolve()
    except OSError:
        return []
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(str(target), followlinks=False):
        dp = Path(dirpath)
        # Prune symlinked subdirectories and hidden/ignored directories
        dirnames[:] = [
            d for d in dirnames if not (dp / d).is_symlink() and not _is_ignored_filename(d)
        ]
        for fname in filenames:
            if _is_ignored_filename(fname):
                continue
            cand = dp / fname
            if cand.is_symlink() or cand.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                resolved_cand = cand.resolve()
                resolved_cand.relative_to(root_resolved)
            except (OSError, ValueError):
                continue
            if cand.is_file():
                files.append(cand)
    return sorted(files)


def _rows_to_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    if col_count == 0:
        return ""
    norm = [
        [str(c).replace("\n", " ").replace("|", "\\|").strip() for c in r]
        + [""] * (col_count - len(r))
        for r in rows
    ]
    header = "| " + " | ".join(norm[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join([header, sep, *body])


def _extract_docx(path: Path) -> list[tuple[int, str]]:
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    parts: list[str] = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if style_name.startswith("heading"):
                digits = "".join(ch for ch in style_name if ch.isdigit())
                level = min(max(int(digits) if digits else 1, 1), 6)
                parts.append(f"{'#' * level} {text}")
            elif style_name == "title":
                parts.append(f"# {text}")
            else:
                parts.append(text)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            md_tbl = _rows_to_markdown_table(rows)
            if md_tbl:
                parts.append(md_tbl)

    combined = "\n\n".join(parts).strip()
    return [(1, combined)] if combined else []


def _extract_pptx(path: Path) -> list[tuple[int, str]]:
    from pptx import Presentation

    prs = Presentation(str(path))
    pages: list[tuple[int, str]] = []
    for idx, slide in enumerate(prs.slides, start=1):
        blocks: list[str] = []
        title_text = ""
        if slide.shapes.title and slide.shapes.title.text:
            title_text = slide.shapes.title.text.strip()
        heading = f"# Slide {idx}: {title_text}" if title_text else f"# Slide {idx}"
        blocks.append(heading)

        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            if shape.has_text_frame:
                lines = [
                    p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()
                ]
                if lines:
                    blocks.append("\n".join(lines))
            if shape.has_table:
                rows = [
                    [cell.text.strip() for cell in row.cells]
                    for row in shape.table.rows
                ]
                md_tbl = _rows_to_markdown_table(rows)
                if md_tbl:
                    blocks.append(md_tbl)

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                blocks.append(f"**Speaker Notes:** {notes}")

        slide_md = "\n\n".join(blocks).strip()
        if slide_md:
            pages.append((idx, slide_md))
    return pages


def _is_markdown_table(block: str) -> bool:
    """Return True if block is a pipe-delimited Markdown table with a separator line."""
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    return (
        lines[0].startswith("|")
        and lines[0].endswith("|")
        and _MD_TABLE_SEP_RE.match(lines[1]) is not None
    )


def _build_tabular_summary(rows: list[list[str]]) -> str:
    """Build a deterministic schema header so small LLMs never have to count columns."""
    headers = [str(c).replace("\n", " ").strip() for c in rows[0]]
    col_count = len(headers)
    data_row_count = max(0, len(rows) - 1)
    numbered = " | ".join(
        f"{idx}. {h or f'col_{idx}'}" for idx, h in enumerate(headers, start=1)
    )
    return (
        f"Dataset Summary: {col_count} columns, {data_row_count} data rows.\n"
        f"Columns ({col_count} total): {numbered}"
    )


def _extract_xlsx(path: Path) -> list[tuple[int, str]]:
    from openpyxl import load_workbook

    wb = load_workbook(str(path), read_only=True, data_only=True)
    pages: list[tuple[int, str]] = []
    try:
        for idx, sheet_name in enumerate(wb.sheetnames, start=1):
            ws = wb[sheet_name]
            rows: list[list[str]] = []
            for row in ws.iter_rows(values_only=True):
                cells = [str(c).strip() if c is not None else "" for c in row]
                if any(cells):
                    rows.append(cells)
            if not rows:
                continue
            summary = _build_tabular_summary(rows)
            md_tbl = _rows_to_markdown_table(rows)
            pages.append((idx, f"# Sheet: {sheet_name}\n\n{summary}\n\n{md_tbl}"))
    finally:
        wb.close()
    return pages


def _extract_csv(path: Path, *, delimiter: str = ",") -> list[tuple[int, str]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    rows = [
        [c.strip() for c in row]
        for row in csv.reader(raw.splitlines(), delimiter=delimiter)
        if any(c.strip() for c in row)
    ]
    if not rows:
        return []
    summary = _build_tabular_summary(rows)
    md_tbl = _rows_to_markdown_table(rows)
    return [(1, f"# {path.stem}\n\n{summary}\n\n{md_tbl}")]


def _extract_geojson_or_json(path: Path) -> list[tuple[int, str]]:
    """Extract clean metadata + sample property table from GeoJSON/STAC/JSON files."""
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except Exception:
        return [(1, raw[:60_000])]

    if isinstance(data, dict) and data.get("type") == "FeatureCollection":
        features = data.get("features") if isinstance(data.get("features"), list) else []
        geom_types = sorted(
            {
                str((feat.get("geometry") or {}).get("type") or "None")
                for feat in features
                if isinstance(feat, dict)
            }
        )
        prop_keys: list[str] = []
        seen_keys: set[str] = set()
        for feat in features[:100]:
            props = feat.get("properties") if isinstance(feat, dict) else None
            if isinstance(props, dict):
                for k in props.keys():
                    ks = str(k)
                    if ks not in seen_keys:
                        seen_keys.add(ks)
                        prop_keys.append(ks)
        lines = [
            f"# GeoJSON FeatureCollection: {path.name}",
            f"- Feature count: {len(features)}",
            f"- Geometry types: {', '.join(geom_types) if geom_types else 'unknown'}",
        ]
        if data.get("crs"):
            lines.append(f"- Declared CRS: {json.dumps(data.get('crs'), ensure_ascii=False)}")
        if data.get("bbox"):
            lines.append(f"- Bounding box: {json.dumps(data.get('bbox'), ensure_ascii=False)}")
        if prop_keys:
            lines.append(f"- Property fields ({len(prop_keys)}): {', '.join(prop_keys[:40])}")
            sample_rows = [prop_keys[:12]]
            for feat in features[:25]:
                props = feat.get("properties") if isinstance(feat, dict) else {}
                if not isinstance(props, dict):
                    props = {}
                sample_rows.append(
                    [str(props.get(k, "")).replace("\n", " ")[:120] for k in prop_keys[:12]]
                )
            md_tbl = _rows_to_markdown_table(sample_rows)
            if md_tbl:
                lines.append("\n## Sample Feature Properties\n\n" + md_tbl)
        return [(1, "\n".join(lines))]

    pretty = json.dumps(data, indent=2, ensure_ascii=False)
    if len(pretty) > 60_000:
        pretty = pretty[:60_000] + "\n... (truncated)"
    return [(1, f"# JSON Metadata: {path.name}\n\n```json\n{pretty}\n```")]


def _describe_pdf_visuals(
    path: Path,
    pages: list[tuple[int, str]],
    provider: LLMProvider,
    llm_model: str,
) -> list[tuple[int, str]]:
    """Use a vision-capable model to describe charts, diagrams, or sparse PDF pages."""
    try:
        caps = provider.get_capabilities(llm_model)
        if not caps.vision:
            return pages
    except Exception:
        return pages

    page_map = dict(pages)
    updated: list[tuple[int, str]] = []
    doc = pymupdf.open(str(path))
    try:
        for page_num in range(1, len(doc) + 1):
            page = doc[page_num - 1]
            existing = page_map.get(page_num, "")
            has_images = len(page.get_images()) > 0
            is_sparse = len(existing.strip()) < 120
            if not (has_images or is_sparse):
                if existing:
                    updated.append((page_num, existing))
                continue

            try:
                png_bytes = page.get_pixmap(dpi=150).tobytes("png")
                resp = provider.chat(
                    llm_model,
                    [
                        {
                            "role": "user",
                            "content": (
                                "Describe any charts, diagrams, schematics, or visual tables on this PDF page "
                                "in concise, factual Markdown so they can be searched later. Skip decorative headers."
                            ),
                            "images": [png_bytes],
                        }
                    ],
                    tools=None,
                    temperature=0.1,
                    num_ctx=4096,
                    think=False,
                )
                desc = resp.content.strip()
            except Exception:
                desc = ""

            if desc:
                combined = (
                    f"{existing}\n\n### Visual Content (Page {page_num})\n{desc}"
                    if existing
                    else f"### Visual Content (Page {page_num})\n{desc}"
                )
                updated.append((page_num, combined.strip()))
            elif existing:
                updated.append((page_num, existing))
    finally:
        doc.close()
    return updated


def _generate_chunk_context(
    filename: str,
    doc_preview: str,
    section: str,
    chunk_text: str,
    provider: LLMProvider,
    llm_model: str,
    *,
    policy_context: dict[str, Any] | None = None,
) -> str:
    """Generate a concise 1-2 sentence contextual summary situating the chunk."""
    try:
        msgs: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": (
                    f"Document: {filename}\n"
                    f"Document excerpt:\n{doc_preview}\n\n"
                    f"Section: {section}\n"
                    f"Chunk:\n{chunk_text}\n\n"
                    "Write 1-2 short factual sentences explaining what this chunk is about "
                    "within the overall document. Return only the context sentences."
                ),
            }
        ]
        safe_msgs, _ = run_before_llm_request(
            msgs,
            dict(policy_context or {"model": llm_model, "purpose": "contextual_ingest"}),
        )
        resp = provider.chat(
            llm_model,
            safe_msgs,
            tools=None,
            temperature=0.1,
            num_ctx=4096,
            think=False,
        )
        return resp.content.replace("\n", " ").strip()
    except Exception:
        return ""


def _ocr_pdf_with_ollama(
    path: Path,
    existing_pages: list[tuple[int, str]],
    provider: LLMProvider,
    ocr_model: str,
    *,
    out_boxes: dict[int, list[dict[str, Any]]] | None = None,
) -> list[tuple[int, str]]:
    """Run dedicated Ollama OCR (e.g. granite-docling or glm-ocr) across rendered PDF pages."""
    preset = resolve_ocr_preset("ollama", ocr_model)
    existing_map = dict(existing_pages)
    doc = pymupdf.open(str(path))
    pages: list[tuple[int, str]] = []
    try:
        for page_num in range(1, len(doc) + 1):
            page = doc[page_num - 1]
            ocr_md = ""
            try:
                png_bytes = page.get_pixmap(dpi=150).tobytes("png")
                resp = provider.chat(
                    preset["model"],
                    [
                        {
                            "role": "user",
                            "content": preset["prompt"],
                            "images": [png_bytes],
                        }
                    ],
                    tools=None,
                    temperature=0.0,
                    num_ctx=4096,
                    think=False,
                )
                raw_out = resp.content.strip()
                if preset["postprocess"] == "doctags":
                    if out_boxes is not None:
                        dt_boxes = extract_doctags_boxes(raw_out)
                        if dt_boxes:
                            out_boxes[page_num] = dt_boxes
                    ocr_md = doctags_to_markdown(raw_out)
                else:
                    ocr_md = raw_out
            except Exception:
                ocr_md = ""

            if ocr_md:
                pages.append((page_num, ocr_md))
            elif existing_map.get(page_num):
                pages.append((page_num, existing_map[page_num]))
    finally:
        doc.close()
    return pages


_PDF_IO_ERRORS: tuple[type[BaseException], ...] = tuple(
    exc
    for exc in (
        FileNotFoundError,
        PermissionError,
        IsADirectoryError,
        getattr(pymupdf, "FileDataError", None),
        getattr(pymupdf, "FileNotFoundError", None),
        getattr(pymupdf, "EmptyFileError", None),
    )
    if isinstance(exc, type) and issubclass(exc, BaseException)
)


def _pymupdf_layout_ready() -> bool:
    """Return True only when pymupdf4llm layout mode is enabled and pymupdf.layout activated cleanly."""
    if not bool(getattr(pymupdf4llm, "_use_layout", False)):
        return False
    if callable(getattr(pymupdf, "_get_layout", None)):
        return True
    try:
        mod = importlib.import_module("pymupdf.layout")
        activate_fn = getattr(mod, "activate", None)
        if callable(activate_fn) and not callable(getattr(pymupdf, "_get_layout", None)):
            activate_fn()
    except Exception:
        return False
    return callable(getattr(pymupdf, "_get_layout", None))


def _extract_pdf_raw_text(path: Path) -> list[tuple[int, str]]:
    """Direct PyMuPDF text extraction fallback when pymupdf4llm cannot process a PDF."""
    doc = pymupdf.open(str(path))
    pages: list[tuple[int, str]] = []
    try:
        for idx in range(1, len(doc) + 1):
            text = (doc[idx - 1].get_text("text") or "").strip()
            if text:
                pages.append((idx, text))
    finally:
        doc.close()
    return pages


def _parse_pymupdf4llm_chunks(raw_pages: Any) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    if isinstance(raw_pages, str):
        cleaned = raw_pages.strip()
        return [(1, cleaned)] if cleaned else []
    for idx, page_obj in enumerate(raw_pages or [], start=1):
        text = (
            (page_obj.get("text") or "")
            if isinstance(page_obj, dict)
            else str(page_obj or "")
        ).strip()
        if text:
            pages.append((idx, text))
    return pages


def _extract_pdf_pages_resilient(
    path: Path,
    *,
    use_rapidocr: bool,
) -> tuple[list[tuple[int, str]], bool]:
    """Extract PDF pages via pymupdf4llm with automatic fallback when pymupdf.layout is unavailable."""
    to_markdown_fn = getattr(pymupdf4llm, "to_markdown", None)
    is_patched = (
        to_markdown_fn is not None
        and getattr(to_markdown_fn, "__module__", "") != "pymupdf4llm"
    )

    if is_patched:
        raw_pages = pymupdf4llm.to_markdown(
            str(path), page_chunks=True, use_ocr=use_rapidocr
        )
        return _parse_pymupdf4llm_chunks(raw_pages), False

    if _pymupdf_layout_ready():
        doc = pymupdf.open(str(path))
        try:
            raw_pages = pymupdf4llm.to_markdown(
                doc, page_chunks=True, use_ocr=use_rapidocr
            )
            return _parse_pymupdf4llm_chunks(raw_pages), bool(use_rapidocr)
        except _PDF_IO_ERRORS:
            raise
        except Exception:
            pass
        finally:
            try:
                doc.close()
            except Exception:
                pass

    # Legacy pymupdf4llm fallback (works without pymupdf.layout; pass an open Document and
    # close it explicitly because pymupdf_rag.to_markdown does not close paths on Windows)
    try:
        from pymupdf4llm.helpers import pymupdf_rag

        doc = pymupdf.open(str(path))
        try:
            raw_pages = pymupdf_rag.to_markdown(doc, page_chunks=True)
            return _parse_pymupdf4llm_chunks(raw_pages), False
        finally:
            try:
                doc.close()
            except Exception:
                pass
    except _PDF_IO_ERRORS:
        raise
    except Exception:
        return _extract_pdf_raw_text(path), False


def _ocr_pdf_with_rapidocr(
    path: Path,
    existing_pages: list[tuple[int, str]],
    *,
    out_boxes: dict[int, list[dict[str, Any]]] | None = None,
    dpi: int = 150,
) -> list[tuple[int, str]]:
    """Run CPU RapidOCR directly on empty/sparse PDF pages (safe when RapidOCR returns None)."""
    from rag_agent.pdf_inspector import get_rapidocr_engine

    ocr_engine = get_rapidocr_engine()
    if ocr_engine is None:
        return existing_pages

    existing_map = dict(existing_pages)
    doc = pymupdf.open(str(path))
    pages: list[tuple[int, str]] = []
    try:
        for page_num in range(1, len(doc) + 1):
            existing = existing_map.get(page_num, "")
            if len(existing.strip()) >= 40:
                pages.append((page_num, existing))
                continue

            page = doc[page_num - 1]
            ocr_lines: list[str] = []
            page_boxes: list[dict[str, Any]] = []
            try:
                pix = page.get_pixmap(dpi=dpi, alpha=False)
                res, _ = ocr_engine(pix.tobytes("png"))
                if res:
                    pw = float(pix.width) or 1.0
                    ph = float(pix.height) or 1.0
                    for item in res:
                        if not isinstance(item, (list, tuple)) or len(item) < 2:
                            continue
                        poly, line_txt = item[0], str(item[1] or "").strip()
                        if not line_txt:
                            continue
                        ocr_lines.append(line_txt)
                        if out_boxes is not None and isinstance(poly, (list, tuple)) and poly:
                            try:
                                xs = [float(pt[0]) / pw for pt in poly]
                                ys = [float(pt[1]) / ph for pt in poly]
                                nx0 = max(0.0, min(1.0, round(min(xs), 4)))
                                ny0 = max(0.0, min(1.0, round(min(ys), 4)))
                                nx1 = max(0.0, min(1.0, round(max(xs), 4)))
                                ny1 = max(0.0, min(1.0, round(max(ys), 4)))
                                if nx1 > nx0 and ny1 > ny0:
                                    page_boxes.append(
                                        {
                                            "x0": nx0,
                                            "y0": ny0,
                                            "x1": nx1,
                                            "y1": ny1,
                                            "text": line_txt[:120],
                                            "source": "rapidocr",
                                        }
                                    )
                            except Exception:
                                pass
            except Exception:
                ocr_lines = []

            ocr_text = "\n".join(ocr_lines).strip()
            if ocr_text:
                if out_boxes is not None and page_boxes:
                    out_boxes[page_num] = page_boxes[:24]
                pages.append((page_num, ocr_text))
            elif existing:
                pages.append((page_num, existing))
    finally:
        doc.close()
    return pages


def extract_pages(
    path: Path,
    enable_ocr: bool = False,
    *,
    ocr_engine: str = "rapidocr",
    ocr_model: str = "ibm/granite-docling:258m",
    enable_vision_parsing: bool = False,
    provider: LLMProvider | None = None,
    llm_model: str = "qwen3.5:4b",
    ollama_host: str = "http://127.0.0.1:11434",
    out_boxes: dict[int, list[dict[str, Any]]] | None = None,
) -> list[tuple[int, str]]:
    """Extract clean Markdown text per 1-based page across supported file formats."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        norm_ocr_engine = ocr_engine.strip().lower()
        use_rapidocr = bool(enable_ocr and norm_ocr_engine == "rapidocr")
        pages, used_layout_ocr = _extract_pdf_pages_resilient(
            path, use_rapidocr=use_rapidocr
        )
        if use_rapidocr and (not used_layout_ocr or not pages):
            pages = _ocr_pdf_with_rapidocr(path, pages, out_boxes=out_boxes)
        if enable_ocr and norm_ocr_engine == "ollama":
            ocr_provider = provider
            created_ocr_provider = False
            if (
                ocr_provider is None
                or type(ocr_provider).__name__
                in {"HFLocalProvider", "OpenAICompatibleProvider", "OpenAICompatProvider"}
                or getattr(ocr_provider, "name", "")
                in {
                    "huggingface",
                    "openai",
                    "openai_compatible",
                    "openai-compatible",
                    "openai_compat",
                    "magnitude",
                }
            ):
                from rag_agent.providers.ollama_provider import OllamaProvider

                ocr_provider = OllamaProvider(host=ollama_host)
                created_ocr_provider = True
            try:
                pages = _ocr_pdf_with_ollama(
                    path, pages, ocr_provider, ocr_model, out_boxes=out_boxes
                )
            finally:
                if created_ocr_provider:
                    close_fn = getattr(ocr_provider, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
        if enable_vision_parsing and provider is not None:
            pages = _describe_pdf_visuals(path, pages, provider, llm_model)
        return pages

    if suffix == ".docx":
        return _extract_docx(path)
    if suffix == ".pptx":
        return _extract_pptx(path)
    if suffix in {".xlsx", ".xlsm"}:
        return _extract_xlsx(path)
    if suffix == ".csv":
        return _extract_csv(path)
    if suffix == ".tsv":
        return _extract_csv(path, delimiter="\t")
    if suffix in {".geojson", ".json"}:
        return _extract_geojson_or_json(path)

    content = path.read_text(encoding="utf-8", errors="replace").strip()
    return [(1, content)] if content else []


def _split_markdown_table(block: str, max_chars: int) -> list[str]:
    """Split a Markdown table on row boundaries while repeating the header in each chunk."""
    lines = [line for line in block.splitlines() if line.strip()]
    if len(lines) <= 3:
        return [block]

    header_block = f"{lines[0]}\n{lines[1]}"
    data_lines = lines[2:]
    chunks: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_block)

    for row_line in data_lines:
        row_cost = 1 + len(row_line)
        if current_rows and current_len + row_cost > max_chars:
            chunks.append(header_block + "\n" + "\n".join(current_rows))
            current_rows = [row_line]
            current_len = len(header_block) + row_cost
        else:
            current_rows.append(row_line)
            current_len += row_cost

    if current_rows:
        chunks.append(header_block + "\n" + "\n".join(current_rows))

    return chunks or [block]


def _split_oversized_block(block: str, max_chars: int) -> list[str]:
    """Split a block larger than max_chars on row, sentence, or whitespace boundaries."""
    if len(block) <= max_chars:
        return [block]

    if _is_markdown_table(block):
        return _split_markdown_table(block, max_chars)

    sentences = _SENTENCE_SPLIT_RE.split(block)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            words = sentence.split(" ")
            buf = ""
            for word in words:
                candidate = f"{buf} {word}".strip() if buf else word
                if len(candidate) <= max_chars:
                    buf = candidate
                else:
                    if buf:
                        pieces.append(buf)
                    buf = word
            if buf:
                pieces.append(buf)
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return pieces


def _pack_blocks_with_overlap(
    blocks: list[str],
    chunk_size_chars: int,
    chunk_overlap_chars: int,
) -> list[str]:
    """Pack paragraph blocks into chunks with tail overlap (skipped for self-contained tables)."""
    expanded: list[str] = []
    for block in blocks:
        expanded.extend(_split_oversized_block(block, chunk_size_chars))

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for part in expanded:
        part_len = len(part)
        sep_len = 2 if current_parts else 0
        if current_parts and current_len + sep_len + part_len > chunk_size_chars:
            chunk_text = "\n\n".join(current_parts).strip()
            if chunk_text:
                chunks.append(chunk_text)

            if chunk_overlap_chars > 0 and chunk_text and not _is_markdown_table(part):
                tail = chunk_text[-chunk_overlap_chars:].lstrip()
                if len(chunk_text) > chunk_overlap_chars and " " in tail:
                    tail = tail.split(" ", 1)[1].lstrip()
                current_parts = [tail] if tail else []
                current_len = len(tail)
            else:
                current_parts = []
                current_len = 0

        current_parts.append(part)
        current_len += (2 if len(current_parts) > 1 else 0) + part_len

    if current_parts:
        final_text = "\n\n".join(current_parts).strip()
        if final_text:
            chunks.append(final_text)

    return chunks


def _segment_page_by_headings(
    page_text: str,
    heading_stack: list[tuple[int, str]],
) -> Iterable[tuple[str, list[str]]]:
    """Yield (section_path, paragraph_blocks) segments while updating heading_stack."""
    lines = page_text.splitlines()
    buf_lines: list[str] = []

    def _current_section() -> str:
        return " > ".join(title for _, title in heading_stack) if heading_stack else "Overview"

    def _flush_paragraphs() -> list[str]:
        raw = "\n".join(buf_lines).strip()
        buf_lines.clear()
        if not raw:
            return []
        return [p.strip() for p in re.split(r"\n{2,}", raw) if p.strip()]

    for line in lines:
        match = _HEADING_RE.match(line.strip())
        if match:
            blocks = _flush_paragraphs()
            if blocks:
                yield _current_section(), blocks
            level = len(match.group(1))
            title = match.group(2).strip(" *`_")
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            buf_lines.append(line.strip())
        else:
            buf_lines.append(line)

    trailing = _flush_paragraphs()
    if trailing:
        yield _current_section(), trailing


def _advance_heading_stack(page_text: str, heading_stack: list[tuple[int, str]]) -> None:
    """Update heading_stack across a skipped page so later pages keep exact section paths."""
    for line in page_text.splitlines():
        match = _HEADING_RE.match(line.strip())
        if not match:
            continue
        level = len(match.group(1))
        title = match.group(2).strip(" *`_")
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, title))


def parse_and_chunk_file(
    path: Path,
    chunk_size_chars: int = 1600,
    chunk_overlap_chars: int = 240,
    enable_ocr: bool = False,
    *,
    ocr_engine: str = "rapidocr",
    ocr_model: str = "ibm/granite-docling:258m",
    enable_vision_parsing: bool = False,
    enable_contextual_summaries: bool = False,
    provider: LLMProvider | None = None,
    llm_model: str = "qwen3.5:4b",
) -> tuple[DocumentMeta, list[ChunkRecord]]:
    """Parse a file into DocumentMeta and contextualized ChunkRecords."""
    resolved = path.resolve()
    sha256 = compute_sha256(resolved)
    doc_id = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:12]
    filename = resolved.name
    boxes_by_page: dict[int, list[dict[str, Any]]] = {}
    pages = extract_pages(
        resolved,
        enable_ocr=enable_ocr,
        ocr_engine=ocr_engine,
        ocr_model=ocr_model,
        enable_vision_parsing=enable_vision_parsing,
        provider=provider,
        llm_model=llm_model,
        out_boxes=boxes_by_page,
    )
    if resolved.suffix.lower() == ".pdf" and not boxes_by_page:
        boxes_by_page = _extract_pdf_boxes_by_page(resolved)

    doc_preview = "\n\n".join(text for _, text in pages)[:1500]
    heading_stack: list[tuple[int, str]] = []
    chunks: list[ChunkRecord] = []
    chunk_idx = 0

    for page_num, page_text in pages:
        page_boxes = boxes_by_page.get(page_num)
        for section_path, blocks in _segment_page_by_headings(page_text, heading_stack):
            packed = _pack_blocks_with_overlap(blocks, chunk_size_chars, chunk_overlap_chars)
            for text in packed:
                header = f"[Document: {filename} | Page: {page_num} | Section: {section_path}]"
                if enable_contextual_summaries and provider is not None:
                    summary = _generate_chunk_context(
                        filename, doc_preview, section_path, text, provider, llm_model
                    )
                    if summary:
                        contextual = f"{header}\n[Context: {summary}]\n{text}"
                    else:
                        contextual = f"{header}\n{text}"
                else:
                    contextual = f"{header}\n{text}"

                chunks.append(
                    ChunkRecord(
                        doc_id=doc_id,
                        filename=filename,
                        page=page_num,
                        section=section_path,
                        chunk_index=chunk_idx,
                        text=text,
                        contextual_text=contextual,
                        bbox_json=_match_chunk_boxes(text, page_boxes),
                    )
                )
                chunk_idx += 1

    meta = DocumentMeta(
        doc_id=doc_id,
        filename=filename,
        path=str(resolved),
        sha256=sha256,
        page_count=len(pages),
        chunk_count=len(chunks),
        indexed_at=datetime.now(timezone.utc).isoformat(),
    )
    return meta, chunks


def sync_paths(
    paths: list[Path],
    store: HybridStore,
    embedder: OllamaEmbedder,
    config: RagConfig,
    *,
    force: bool = False,
    prune: bool = False,
    provider: LLMProvider | None = None,
) -> SyncResult:
    """Synchronize files/folders into a workspace store, optionally pruning deleted files."""
    if force:
        store.clear()
    else:
        store.validate_embed_compatibility(config.embed_model)

    ocr_warning: str | None = None
    if config.enable_ocr:
        if config.ocr_engine == "rapidocr" and not ocr_available():
            ocr_warning = (
                "OCR requested (`enable_ocr=True`) but `rapidocr-onnxruntime` is not installed. "
                "Scanned image PDFs may yield empty text until `rapidocr-onnxruntime` is installed."
            )
        elif config.ocr_engine == "ollama" and provider is None and not getattr(config, "ollama_host", ""):
            ocr_warning = (
                f"Ollama OCR requested (`ocr_model={config.ocr_model}`), but no LLM provider instance was supplied."
            )

    discovered_map: dict[Path, Path] = {}
    dir_roots: list[Path] = []
    for p in paths:
        if p.is_dir():
            dir_roots.append(p.resolve())
        for found in discover_files(p):
            discovered_map[found.resolve()] = found.resolve()

    indexed = 0
    skipped = 0
    empty = 0
    total_pages_indexed = 0
    total_pages_skipped = 0
    failed_files: list[dict[str, str]] = []

    for resolved_path in sorted(discovered_map.values()):
        try:
            sha256 = compute_sha256(resolved_path)
            doc_id = hashlib.sha1(str(resolved_path).encode("utf-8")).hexdigest()[:12]
            prev_file_sha = None if force else store.get_document_sha256(doc_id)
            is_update = prev_file_sha is not None and prev_file_sha != sha256
            if prev_file_sha == sha256:
                skipped += 1
                total_pages_skipped += len(store.get_document_page_hashes(doc_id))
                continue

            boxes_by_page: dict[int, list[dict[str, Any]]] = {}
            pages = extract_pages(
                resolved_path,
                enable_ocr=config.enable_ocr,
                ocr_engine=config.ocr_engine,
                ocr_model=config.ocr_model,
                enable_vision_parsing=config.enable_vision_parsing,
                provider=provider,
                llm_model=config.llm_model,
                ollama_host=config.ollama_host,
                out_boxes=boxes_by_page,
            )
            if not pages:
                empty += 1
                continue
            if resolved_path.suffix.lower() == ".pdf" and not boxes_by_page:
                boxes_by_page = _extract_pdf_boxes_by_page(resolved_path)
        except Exception as exc:
            failed_files.append({"filename": resolved_path.name, "error": str(exc)})
            continue

        stored_page_hashes = (
            store.get_document_page_hashes(doc_id) if prev_file_sha is not None else {}
        )
        stored_by_page = (
            store.get_document_chunks_and_vectors_by_page(doc_id)
            if stored_page_hashes
            else {}
        )

        doc_preview = "\n\n".join(text for _, text in pages)[:1500]
        filename = resolved_path.name
        heading_stack: list[tuple[int, str]] = []
        new_page_hashes: dict[int, str] = {}
        assembled: list[tuple[ChunkRecord, np.ndarray | None]] = []
        pending_texts: list[str] = []

        for page_num, page_text in pages:
            page_boxes = boxes_by_page.get(page_num)
            incoming_section = (
                " > ".join(title for _, title in heading_stack) if heading_stack else "Overview"
            )
            page_sha = compute_page_sha256(
                page_text,
                section_prefix=incoming_section,
                chunk_size_chars=config.chunk_size_chars,
                chunk_overlap_chars=config.chunk_overlap_chars,
                enable_contextual_summaries=config.enable_contextual_summaries,
            )
            new_page_hashes[page_num] = page_sha

            cached_pairs = (
                stored_by_page.get(page_num)
                if stored_page_hashes.get(page_num) == page_sha
                else None
            )
            if cached_pairs:
                for old_rec, old_vec in cached_pairs:
                    reused = ChunkRecord(
                        doc_id=doc_id,
                        filename=filename,
                        page=old_rec.page,
                        section=old_rec.section,
                        chunk_index=len(assembled),
                        text=old_rec.text,
                        contextual_text=old_rec.contextual_text,
                        bbox_json=getattr(old_rec, "bbox_json", ""),
                    )
                    assembled.append((reused, old_vec))
                _advance_heading_stack(page_text, heading_stack)
                total_pages_skipped += 1
                continue

            total_pages_indexed += 1
            for section_path, blocks in _segment_page_by_headings(page_text, heading_stack):
                packed = _pack_blocks_with_overlap(
                    blocks, config.chunk_size_chars, config.chunk_overlap_chars
                )
                for text in packed:
                    header = f"[Document: {filename} | Page: {page_num} | Section: {section_path}]"
                    if config.enable_contextual_summaries and provider is not None:
                        summary = _generate_chunk_context(
                            filename,
                            doc_preview,
                            section_path,
                            text,
                            provider,
                            config.llm_model,
                            policy_context={
                                "license_key": config.license_key,
                                "config_file": str(config.config_file),
                                "provider": config.provider,
                                "model": config.llm_model,
                                "workspace": config.active_workspace,
                                "purpose": "contextual_ingest",
                            },
                        )
                        contextual = (
                            f"{header}\n[Context: {summary}]\n{text}"
                            if summary
                            else f"{header}\n{text}"
                        )
                    else:
                        contextual = f"{header}\n{text}"

                    rec = ChunkRecord(
                        doc_id=doc_id,
                        filename=filename,
                        page=page_num,
                        section=section_path,
                        chunk_index=len(assembled),
                        text=text,
                        contextual_text=contextual,
                        bbox_json=_match_chunk_boxes(text, page_boxes),
                    )
                    assembled.append((rec, None))
                    pending_texts.append(contextual)

        if not assembled:
            empty += 1
            continue

        all_chunks = [rec for rec, _ in assembled]
        if pending_texts:
            if (
                config.enable_late_chunking
                and len(pending_texts) == len(all_chunks)
                and hasattr(embedder, "embed_document_late_chunking")
            ):
                cursor = 0
                parts: list[str] = []
                spans: list[tuple[int, int]] = []
                for idx_c, c_text in enumerate(pending_texts):
                    if idx_c > 0:
                        parts.append("\n\n")
                        cursor += 2
                    parts.append(c_text)
                    spans.append((cursor, cursor + len(c_text)))
                    cursor += len(c_text)
                new_vectors = embedder.embed_document_late_chunking("".join(parts), spans)
            else:
                new_vectors = embedder.embed_documents(pending_texts)
            new_idx = 0
            ordered_vecs: list[np.ndarray] = []
            for _, old_vec in assembled:
                if old_vec is not None:
                    ordered_vecs.append(np.asarray(old_vec, dtype=np.float32).reshape(-1))
                else:
                    ordered_vecs.append(np.asarray(new_vectors[new_idx], dtype=np.float32).reshape(-1))
                    new_idx += 1
            dims = {v.shape[0] for v in ordered_vecs}
            if len(dims) != 1:
                vectors = embedder.embed_documents([c.contextual_text for c in all_chunks])
            else:
                vectors = np.vstack(ordered_vecs).astype(np.float32, copy=False)
        else:
            vectors = np.vstack(
                [np.asarray(vec, dtype=np.float32).reshape(-1) for _, vec in assembled if vec is not None]
            ).astype(np.float32, copy=False)

        embed_dim = int(vectors.shape[1]) if vectors.ndim == 2 and vectors.shape[0] > 0 else 0
        if embed_dim > 0:
            store.validate_embed_compatibility(config.embed_model, embed_dim=embed_dim)
            store.record_embed_info(config.embed_model, embed_dim)

        meta = DocumentMeta(
            doc_id=doc_id,
            filename=filename,
            path=str(resolved_path),
            sha256=sha256,
            page_count=len(pages),
            chunk_count=len(all_chunks),
            indexed_at=datetime.now(timezone.utc).isoformat(),
        )
        store.upsert_document(
            meta,
            all_chunks,
            vectors,
            page_hashes=new_page_hashes,
            keep_history=is_update,
        )
        indexed += 1

    deleted = 0
    if prune and dir_roots:
        stale_ids: list[str] = []
        for stored_path_str, (doc_id, _) in store.list_document_paths().items():
            stored_path = Path(stored_path_str)
            in_synced_scope = any(
                stored_path.is_relative_to(root) for root in dir_roots
            )
            if in_synced_scope and not stored_path.exists():
                stale_ids.append(doc_id)
        if stale_ids:
            deleted = store.delete_documents(stale_ids)

    return SyncResult(
        indexed=indexed,
        skipped=skipped,
        deleted=deleted,
        empty=empty,
        total_chunks=store.total_chunks(),
        ocr_warning=ocr_warning,
        pages_indexed=total_pages_indexed,
        pages_skipped=total_pages_skipped,
        failed=failed_files,
    )
