"""Export saved chat threads and bookmarked citations to Markdown, Word (.docx), and PDF."""

from __future__ import annotations

import io
from typing import Any

import pymupdf
from docx import Document


def _collect_turns_and_sources(
    thread: dict[str, Any],
    *,
    bookmarked_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    msgs = thread.get("messages", [])
    if bookmarked_only:
        filtered: list[dict[str, Any]] = []
        last_user: dict[str, Any] | None = None
        for m in msgs:
            if m.get("role") == "user":
                last_user = m
            elif m.get("role") == "assistant" and m.get("bookmarked"):
                if last_user is not None and last_user not in filtered:
                    filtered.append(last_user)
                filtered.append(m)
        msgs = filtered

    seen_sources: set[tuple[str, int, str]] = set()
    cited_sources: list[dict[str, Any]] = []
    for m in msgs:
        for src in m.get("sources") or []:
            key = (
                str(src.get("filename", "")),
                int(src.get("page", 0)),
                str(src.get("section", "")),
            )
            if key not in seen_sources:
                seen_sources.add(key)
                cited_sources.append(src)
    return msgs, cited_sources


def export_thread_markdown(
    thread: dict[str, Any],
    *,
    bookmarked_only: bool = False,
    compliance_banner: str | None = None,
    compliance_footer: str | None = None,
) -> str:
    """Render a conversation thread and its cited sources as Markdown."""
    msgs, sources = _collect_turns_and_sources(thread, bookmarked_only=bookmarked_only)
    lines: list[str] = []
    if compliance_banner:
        lines.extend([f"> {compliance_banner}", ""])
    lines.extend(
        [
            f"# {thread.get('title', 'Research Summary')}",
            "",
            f"- **Workspace:** `{thread.get('workspace', 'default')}`",
            f"- **Model:** `{thread.get('model', '-')}`",
            f"- **Updated:** {thread.get('updated_at', '')}",
            "",
            "---",
            "",
        ]
    )

    if not msgs:
        lines.append("_No matching messages to export._")
    else:
        for m in msgs:
            role_label = "Question" if m.get("role") == "user" else "Answer"
            star = " ★" if m.get("bookmarked") else ""
            lines.append(f"## {role_label}{star}")
            lines.append("")
            lines.append(str(m.get("content", "")).strip())
            if m.get("role") == "assistant" and m.get("mode"):
                lines.append("")
                lines.append(
                    f"_Mode: {m['mode']} | Top Rerank: {float(m.get('top_rerank_score', 0.0)):.3f}_"
                )
            lines.append("")

    if sources:
        lines.extend(["---", "", "## Cited Sources Appendix", ""])
        for idx, s in enumerate(sources, start=1):
            score = (
                f" (rerank={float(s['rerank_score']):.3f})"
                if s.get("rerank_score") is not None
                else ""
            )
            lines.append(
                f"{idx}. **{s.get('filename')}**, p.{s.get('page')} — *{s.get('section')}*{score}"
            )
    if compliance_footer:
        lines.extend(["", "---", "", f"_{compliance_footer}_"])
    return "\n".join(lines).strip() + "\n"


def export_thread_docx(
    thread: dict[str, Any],
    *,
    bookmarked_only: bool = False,
    compliance_banner: str | None = None,
    compliance_footer: str | None = None,
) -> bytes:
    """Render a conversation thread and cited sources into Word (.docx) bytes."""
    msgs, sources = _collect_turns_and_sources(thread, bookmarked_only=bookmarked_only)
    doc = Document()
    if compliance_banner:
        doc.add_paragraph(str(compliance_banner))
    doc.add_heading(str(thread.get("title", "Research Summary")), level=1)
    doc.add_paragraph(
        f"Workspace: {thread.get('workspace', 'default')} | "
        f"Model: {thread.get('model', '-')} | "
        f"Updated: {thread.get('updated_at', '')}"
    )

    if not msgs:
        doc.add_paragraph("No matching messages to export.")
    else:
        for m in msgs:
            role_label = "Question" if m.get("role") == "user" else "Answer"
            star = " (Bookmarked)" if m.get("bookmarked") else ""
            doc.add_heading(f"{role_label}{star}", level=2)
            doc.add_paragraph(str(m.get("content", "")).strip())

    if sources:
        doc.add_heading("Cited Sources Appendix", level=2)
        tbl = doc.add_table(rows=1, cols=4)
        hdr = tbl.rows[0].cells
        hdr[0].text = "Filename"
        hdr[1].text = "Page"
        hdr[2].text = "Section"
        hdr[3].text = "Rerank"
        for s in sources:
            row = tbl.add_row().cells
            row[0].text = str(s.get("filename", ""))
            row[1].text = str(s.get("page", ""))
            row[2].text = str(s.get("section", ""))
            row[3].text = (
                f"{float(s['rerank_score']):.3f}"
                if s.get("rerank_score") is not None
                else "-"
            )

    if compliance_footer:
        doc.add_paragraph(str(compliance_footer))

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def export_thread_pdf(
    thread: dict[str, Any],
    *,
    bookmarked_only: bool = False,
    compliance_banner: str | None = None,
    compliance_footer: str | None = None,
) -> bytes:
    """Render a conversation thread and cited sources into multi-page PDF bytes."""
    md_text = export_thread_markdown(
        thread,
        bookmarked_only=bookmarked_only,
        compliance_banner=compliance_banner,
        compliance_footer=compliance_footer,
    )
    doc = pymupdf.open()
    width, height = 612.0, 792.0
    margin = 48.0
    fontsize = 10.5
    line_height = fontsize * 1.4
    max_chars_per_line = 86

    wrapped_lines: list[str] = []
    for raw_line in md_text.splitlines():
        if not raw_line.strip():
            wrapped_lines.append("")
            continue
        words = raw_line.split(" ")
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip() if cur else w
            if len(cand) <= max_chars_per_line:
                cur = cand
            else:
                if cur:
                    wrapped_lines.append(cur)
                cur = w
        if cur:
            wrapped_lines.append(cur)

    lines_per_page = int((height - 2 * margin) // line_height)
    for start in range(0, max(1, len(wrapped_lines)), lines_per_page):
        page = doc.new_page(width=width, height=height)
        chunk = "\n".join(wrapped_lines[start : start + lines_per_page])
        rect = pymupdf.Rect(margin, margin, width - margin, height - margin)
        page.insert_textbox(rect, chunk, fontsize=fontsize, fontname="helv", color=(0.1, 0.1, 0.1))

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes
