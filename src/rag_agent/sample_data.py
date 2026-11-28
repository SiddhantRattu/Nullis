"""Programmatic sample PDF generator for verifying the RAG pipeline end-to-end."""

from __future__ import annotations

from pathlib import Path

import pymupdf


def _render_pages(out_path: Path, pages: list[list[tuple[str, str]]]) -> None:
    """Render structured (kind, text) blocks to a clean multi-page PDF."""
    doc = pymupdf.open()
    for blocks in pages:
        page = doc.new_page(width=612, height=792)  # US Letter
        y = 54.0
        left = 54.0
        width = 504.0

        for kind, text in blocks:
            if kind == "h1":
                fontsize, fontname, gap = 18.0, "helv", 12.0
                color = (0.08, 0.16, 0.32)
            elif kind == "h2":
                fontsize, fontname, gap = 13.5, "helv", 8.0
                color = (0.12, 0.24, 0.45)
            else:
                fontsize, fontname, gap = 10.5, "helv", 8.0
                color = (0.1, 0.1, 0.1)

            # Estimate height generously and draw with insert_textbox
            rect = pymupdf.Rect(left, y, left + width, 748.0)
            used_rect = page.insert_textbox(
                rect,
                text,
                fontsize=fontsize,
                fontname=fontname,
                color=color,
                align=0,
            )
            # insert_textbox returns remaining height (>= 0) or negative if overflow
            if used_rect >= 0:
                lines = max(1, text.count("\n") + 1 + len(text) // 78)
                y += lines * (fontsize * 1.32) + gap
            else:
                y += 40.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    doc.close()


def generate_sample_pdfs(samples_dir: Path = Path("data/samples")) -> list[Path]:
    """Create two multi-page technical PDFs with cross-referenced facts."""
    arch_path = samples_dir / "nebula_architecture_spec.pdf"
    runbook_path = samples_dir / "nebula_ops_runbook.pdf"

    arch_pages = [
        [
            ("h1", "Nebula Vector Platform Architecture Specification (v2.4)"),
            (
                "body",
                "This document defines the core runtime architecture, ingestion limits, storage topology, and security controls for the Nebula Vector Platform v2.4.",
            ),
            ("h2", "1. Ingestion Gateway"),
            (
                "body",
                "The Ingestion Gateway terminates external batch write requests before dispatching chunks to embedding workers. Maximum payload size is 12 MB per HTTP POST request, supporting UTF-8 JSON and Apache Parquet payloads. Sustained tenant rate limit is 450 requests/sec per tenant.",
            ),
            (
                "body",
                "When the internal burst queue exceeds 85% capacity, the gateway rejects incoming batches with HTTP 429 and structured error code ERR-ING-429. Clients must implement exponential backoff starting at 250 ms with full jitter, doubling up to a maximum of 5 retries (total backoff cap 7750 ms).",
            ),
        ],
        [
            ("h2", "2. Storage and Vector Indexing Engine"),
            (
                "body",
                "Each Nebula collection is partitioned into 16 primary shards with 2 replicas per shard for high availability. Approximate nearest-neighbor search uses HNSW graphs configured with M=32 and ef_construction=200.",
            ),
            (
                "body",
                "The embedding pipeline stores 768-dimensional float16 quantized vectors in NVMe-backed memory-mapped segments. Hybrid lexical indexing runs alongside dense vectors using BM25 inverted lists refreshed every 5 seconds.",
            ),
        ],
        [
            ("h2", "3. Security and Authentication"),
            (
                "body",
                "All API clients authenticate using short-lived JWT access tokens with a TTL of 15 minutes, paired with rotating refresh tokens valid for 7 days.",
            ),
            (
                "body",
                "Internal service-to-service traffic enforces mTLS with automated certificate rotation every 90 days and a minimum protocol version of TLS 1.3.",
            ),
        ],
    ]

    runbook_pages = [
        [
            ("h1", "Nebula Production Operations Runbook"),
            (
                "body",
                "Standard operating procedures for on-call engineers managing Nebula Vector Platform production clusters.",
            ),
            ("h2", "1. Incident Triage and Error ERR-ING-429"),
            (
                "body",
                "Severity SLAs: P1 incidents require acknowledgment within 10 minutes; P2 incidents require acknowledgment within 30 minutes.",
            ),
            (
                "body",
                "Mitigation procedure for ERR-ING-429 (Ingestion Backpressure): Step 1: Inspect tenant burst queue depth in Grafana dashboard ING-Q-04. Step 2: Scale worker concurrency from 8 to 16 using command: nebula-ctl scale ingest --workers 16. Step 3: Drain the dead-letter queue at /var/spool/nebula/dlq only after burst queue depth drops below 40%.",
            ),
        ],
        [
            ("h2", "2. Failover and Backup Retention"),
            (
                "body",
                "Primary cluster region eu-central-1 fails over automatically to standby region eu-west-1 with a Recovery Point Objective (RPO) of 30 seconds and Recovery Time Objective (RTO) of 4 minutes.",
            ),
            (
                "body",
                "Backup Retention Policy: Incremental shard snapshots are retained for 30 days hot on S3 Standard, followed by 365 days cold archival in Glacier Deep Archive.",
            ),
        ],
        [
            ("h2", "3. On-Call Escalation and Maintenance Windows"),
            (
                "body",
                "Primary on-call must escalate immediately to the Storage Guild Lead if any shard rebalance runs longer than 45 minutes or if replica replication lag exceeds 120 seconds.",
            ),
            (
                "body",
                "Routine cluster maintenance and kernel patching occur during the weekly window on Sundays from 02:00 UTC to 04:00 UTC.",
            ),
        ],
    ]

    _render_pages(arch_path, arch_pages)
    _render_pages(runbook_path, runbook_pages)
    return [arch_path, runbook_path]
