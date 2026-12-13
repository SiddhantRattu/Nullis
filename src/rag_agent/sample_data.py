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


def generate_proof_tour_samples(samples_dir: Path = Path("data/samples/proof_tour")) -> list[Path]:
    """Generate a 60-second residential lease PDF + household budget CSV for Proof Tour onboarding."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    lease_path = samples_dir / "sample_apartment_lease.pdf"
    budget_path = samples_dir / "sample_household_budget.csv"

    lease_pages = [
        [
            ("h1", "Residential Apartment Lease Agreement — Oakridge Commons #4B"),
            (
                "body",
                "Premises: 412 Oakridge Avenue, Apt 4B. Lease Term: 12 months beginning January 1, 2026 and ending December 31, 2026.",
            ),
            ("h2", "1. Monthly Rent, Security Deposit & Late Fees"),
            (
                "body",
                "Monthly Base Rent is $2,450.00 due on the 1st of each calendar month. Tenant paid a refundable Security Deposit of $3,675.00 (1.5x monthly rent) prior to move-in.",
            ),
            (
                "body",
                "Grace period ends on the 5th day of each month; a late fee of $75.00 applies beginning on the 6th.",
            ),
        ],
        [
            ("h2", "2. Pet Addendum & Quiet Hours"),
            (
                "body",
                "Up to two indoor pets (under 45 lbs each) are permitted with a one-time Pet Deposit of $350.00 plus monthly Pet Rent of $45.00 per month.",
            ),
            (
                "body",
                "Building quiet hours are enforced daily from 10:00 PM to 7:00 AM. Landlord covers cold water and trash; Tenant pays electricity, gas, and fiber internet.",
            ),
        ],
        [
            ("h2", "3. Renewal, Notice Period & Early Termination"),
            (
                "body",
                "Either party must deliver at least 60 days written notice before lease expiration to vacate without automatic month-to-month renewal.",
            ),
            (
                "body",
                "Early lease termination requires 60 days written notice plus an early release fee equal to one month of base rent ($2,450.00).",
            ),
        ],
    ]
    _render_pages(lease_path, lease_pages)

    budget_lines = [
        "month,category,budget_usd,actual_usd",
        "2026-01,Rent,2450,2450",
        "2026-01,Pet_Rent,45,45",
        "2026-01,Utilities,180,212",
        "2026-01,Groceries,550,534",
        "2026-01,Internet,75,75",
        "2026-02,Rent,2450,2450",
        "2026-02,Pet_Rent,45,45",
        "2026-02,Utilities,180,195",
        "2026-02,Groceries,550,588",
        "2026-02,Insurance,110,110",
    ]
    budget_path.write_text("\n".join(budget_lines) + "\n", encoding="utf-8")
    return [lease_path, budget_path]


def generate_geo_sample_workspace(samples_dir: Path = Path("data/samples/geo_lab")) -> list[Path]:
    """Generate a scientific Geo & Hydrology sample bundle (report PDF + sensor CSV + GeoJSON)."""
    import json as _json

    samples_dir.mkdir(parents=True, exist_ok=True)
    report_path = samples_dir / "watershed_field_report.pdf"
    sensor_path = samples_dir / "usgs_sensor_stream.csv"
    geojson_path = samples_dir / "study_sites.geojson"

    report_pages = [
        [
            ("h1", "Cascade Alpine Watershed Monitoring Protocol (CF-1.8 / USGS QA/QC)"),
            (
                "body",
                "Project Area CRS: EPSG:32610 (WGS 84 / UTM zone 10N) for metric basin calculations; exchange catalogs serialized in EPSG:4326.",
            ),
            ("h2", "1. Sensor Instrumentation & Sentinel Policy"),
            (
                "body",
                "Stations WSH-101 and WSH-102 record discharge (m3/s), water temperature (degC), and specific conductance (uS/cm) every 15 minutes.",
            ),
            (
                "body",
                "Telemetry dropouts and iced-over transducer readings are encoded as -9999 or NaN. Any aggregation script MUST treat -9999 as missing before computing station means.",
            ),
        ],
        [
            ("h2", "2. CF-Conventions 1.8 & STAC Archival Rules"),
            (
                "body",
                "Derived NetCDF grids must include Conventions = 'CF-1.8', standard_name attributes, UDUNITS-compliant units strings, and ISO-8601 time_coverage_start / time_coverage_end metadata.",
            ),
        ],
    ]
    _render_pages(report_path, report_pages)

    sensor_lines = [
        "timestamp_utc,station_id,discharge_m3s,water_temp_c,conductance_us_cm,qaqc_flag",
        "2026-10-01T00:00Z,WSH-101,4.25,7.4,112,A",
        "2026-10-01T00:15Z,WSH-101,-9999,7.3,113,M",
        "2026-10-01T00:30Z,WSH-101,4.45,7.5,114,A",
        "2026-10-01T00:00Z,WSH-102,2.10,6.8,95,A",
        "2026-10-01T00:15Z,WSH-102,2.30,-9999,96,M",
        "2026-10-01T00:30Z,WSH-102,2.20,6.9,97,A",
    ]
    sensor_path.write_text("\n".join(sensor_lines) + "\n", encoding="utf-8")

    fc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:4326"}},
        "bbox": [-121.75, 44.10, -121.60, 44.22],
        "features": [
            {
                "type": "Feature",
                "properties": {"station_id": "WSH-101", "elevation_m": 1420, "biome": "Subalpine Conifer"},
                "geometry": {"type": "Point", "coordinates": [-121.72, 44.15]},
            },
            {
                "type": "Feature",
                "properties": {"station_id": "WSH-102", "elevation_m": 1685, "biome": "Alpine Meadow"},
                "geometry": {"type": "Point", "coordinates": [-121.64, 44.20]},
            },
        ],
    }
    geojson_path.write_text(_json.dumps(fc, indent=2), encoding="utf-8")
    return [report_path, sensor_path, geojson_path]
