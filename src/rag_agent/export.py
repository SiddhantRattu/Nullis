"""Export saved chat threads and bookmarked citations to Markdown, Word (.docx), and PDF."""

from __future__ import annotations

import io
import json
from pathlib import Path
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
    art50_footer: bool = False,
    sign_provenance: bool = False,
    provenance_meta: dict[str, Any] | None = None,
    key_dir: Path | None = None,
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
    eff_footer = compliance_footer
    if art50_footer:
        art50_line = "AI-Assisted — Verified with Nullis CiteFix (EU AI Act Art. 50)"
        eff_footer = f"{eff_footer} | {art50_line}" if eff_footer else art50_line
    if eff_footer:
        lines.extend(["", "---", "", f"_{eff_footer}_"])

    md_body = "\n".join(lines).strip() + "\n"
    if sign_provenance:
        from rag_agent.provenance import PROVENANCE_PREFIX, sign_provenance_manifest

        pmeta = dict(provenance_meta or {})
        manifest = sign_provenance_manifest(
            content_text=md_body,
            workspace=str(pmeta.get("workspace") or thread.get("workspace") or "default"),
            model=str(pmeta.get("model") or thread.get("model") or ""),
            source_hashes=pmeta.get("source_hashes"),
            citefix_support_rate=pmeta.get("citefix_support_rate"),
            model_sha256=str(pmeta.get("model_sha256") or ""),
            key_dir=key_dir,
        )
        compact = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False)
        md_body = f"{md_body}\n<!-- {PROVENANCE_PREFIX}{compact} -->\n"
    return md_body


def export_thread_docx(
    thread: dict[str, Any],
    *,
    bookmarked_only: bool = False,
    compliance_banner: str | None = None,
    compliance_footer: str | None = None,
    art50_footer: bool = False,
    sign_provenance: bool = False,
    provenance_meta: dict[str, Any] | None = None,
    key_dir: Path | None = None,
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

    eff_footer = compliance_footer
    if art50_footer:
        art50_line = "AI-Assisted — Verified with Nullis CiteFix (EU AI Act Art. 50)"
        eff_footer = f"{eff_footer} | {art50_line}" if eff_footer else art50_line
    if eff_footer:
        doc.add_paragraph(str(eff_footer))

    buf = io.BytesIO()
    doc.save(buf)
    if not sign_provenance:
        return buf.getvalue()

    import zipfile
    from rag_agent.provenance import sign_provenance_manifest

    pmeta = dict(provenance_meta or {})
    body_text = "\n".join(par.text for par in doc.paragraphs)
    manifest = sign_provenance_manifest(
        content_text=body_text,
        workspace=str(pmeta.get("workspace") or thread.get("workspace") or "default"),
        model=str(pmeta.get("model") or thread.get("model") or ""),
        source_hashes=pmeta.get("source_hashes"),
        citefix_support_rate=pmeta.get("citefix_support_rate"),
        model_sha256=str(pmeta.get("model_sha256") or ""),
        key_dir=key_dir,
    )
    out_buf = io.BytesIO()
    buf.seek(0)
    with zipfile.ZipFile(buf, "r") as zin, zipfile.ZipFile(out_buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                ct = data.decode("utf-8")
                if "/customXml/nullis_provenance.json" not in ct:
                    ct = ct.replace(
                        "</Types>",
                        '<Override PartName="/customXml/nullis_provenance.json" ContentType="application/json"/></Types>',
                    )
                data = ct.encode("utf-8")
            zout.writestr(item, data)
        zout.writestr(
            "customXml/nullis_provenance.json",
            json.dumps(manifest, separators=(",", ":"), ensure_ascii=False),
        )
    return out_buf.getvalue()


def export_thread_pdf(
    thread: dict[str, Any],
    *,
    bookmarked_only: bool = False,
    compliance_banner: str | None = None,
    compliance_footer: str | None = None,
    art50_footer: bool = False,
    sign_provenance: bool = False,
    provenance_meta: dict[str, Any] | None = None,
    key_dir: Path | None = None,
) -> bytes:
    """Render a conversation thread and cited sources into multi-page PDF bytes."""
    md_text = export_thread_markdown(
        thread,
        bookmarked_only=bookmarked_only,
        compliance_banner=compliance_banner,
        compliance_footer=compliance_footer,
        art50_footer=art50_footer,
    )
    # Normalize non-Latin1 punctuation/symbols cleanly for PyMuPDF Base14 Helvetica rendering
    _pdf_trans = str.maketrans(
        {
            "\u2605": "*",
            "\u2014": "--",
            "\u2013": "-",
            "\u2018": "'",
            "\u2019": "'",
            "\u201c": '"',
            "\u201d": '"',
            "\u2022": "-",
            "\u2026": "...",
            "\u00a0": " ",
            "\u2264": "<=",
            "\u2265": ">=",
            "\u2192": "->",
        }
    )
    safe_md_text = md_text.translate(_pdf_trans)

    doc = pymupdf.open()
    try:
        width, height = 612.0, 792.0
        margin = 48.0
        fontsize = 10.5
        line_height = fontsize * 1.4
        max_chars_per_line = 82

        wrapped_lines: list[str] = []
        for raw_line in safe_md_text.splitlines():
            if not raw_line.strip():
                wrapped_lines.append("")
                continue
            words = raw_line.split(" ")
            cur = ""
            for w in words:
                while len(w) > max_chars_per_line:
                    if cur:
                        wrapped_lines.append(cur)
                        cur = ""
                    wrapped_lines.append(w[:max_chars_per_line])
                    w = w[max_chars_per_line:]
                cand = f"{cur} {w}".strip() if cur else w
                if len(cand) <= max_chars_per_line:
                    cur = cand
                else:
                    if cur:
                        wrapped_lines.append(cur)
                    cur = w
            if cur:
                wrapped_lines.append(cur)

        lines_per_page = max(1, int((height - 2 * margin) // line_height) - 1)
        idx = 0
        total_lines = len(wrapped_lines)
        while idx < max(1, total_lines):
            page = doc.new_page(width=width, height=height)
            rect = pymupdf.Rect(margin, margin, width - margin, height - margin)
            span = min(lines_per_page, max(1, total_lines - idx))
            while span > 1:
                chunk = "\n".join(wrapped_lines[idx : idx + span])
                spare = page.insert_textbox(
                    rect, chunk, fontsize=fontsize, fontname="helv", color=(0.1, 0.1, 0.1)
                )
                if spare >= 0:
                    break
                # Overflowed: clear page and fit fewer lines cleanly
                doc.delete_page(-1)
                page = doc.new_page(width=width, height=height)
                span = max(1, span - 4)
            else:
                chunk = "\n".join(wrapped_lines[idx : idx + span])
                page.insert_textbox(
                    rect, chunk, fontsize=fontsize, fontname="helv", color=(0.1, 0.1, 0.1)
                )
            idx += span

        if sign_provenance:
            from rag_agent.provenance import PROVENANCE_PREFIX, sign_provenance_manifest

            pmeta = dict(provenance_meta or {})
            body_text = "\n".join(page.get_text("text") for page in doc)
            manifest = sign_provenance_manifest(
                content_text=body_text,
                workspace=str(pmeta.get("workspace") or thread.get("workspace") or "default"),
                model=str(pmeta.get("model") or thread.get("model") or ""),
                source_hashes=pmeta.get("source_hashes"),
                citefix_support_rate=pmeta.get("citefix_support_rate"),
                model_sha256=str(pmeta.get("model_sha256") or ""),
                key_dir=key_dir,
            )
            compact = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False)
            doc.set_metadata({"keywords": f"{PROVENANCE_PREFIX}{compact}", "producer": "Nullis"})

        return doc.tobytes()
    finally:
        doc.close()
