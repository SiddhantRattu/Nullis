"""Phase 9 Commercial Readiness: vertical domain templates, offline licensing, and tamper-evident audit logs."""

from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import io
import json
import os
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

GENESIS_HASH = "0" * 64
# Embedded vendor Ed25519 public key only (the matching private key is NEVER shipped in client code).
# Override with RAG_LICENSE_PUBLIC_KEY when testing or self-hosting custom license issuers.
DEFAULT_PUBLIC_KEY_B64 = "_vgRKHONXqrUThEkI45l0c4kfucIzldcrb5naoLAYk8"
_LICENSE_PREFIX = "NULLIS2"
_LEGACY_SYMMETRIC_PREFIXES = {"LRAG1", "NULLIS1"}

LICENSE_TIERS: dict[str, dict[str, Any]] = {
    "community": {
        "label": "Community (Apache-2.0)",
        "features": [
            "hybrid_rag",
            "onnx_reranker",
            "multi_workspace",
            "batch_extract",
            "finetune_export",
            "audit_view",
        ],
    },
    "pro": {
        "label": "Pro Workstation",
        "features": [
            "hybrid_rag",
            "onnx_reranker",
            "multi_workspace",
            "batch_extract",
            "finetune_export",
            "audit_view",
            "audit_compliance_export",
            "vertical_templates_pro",
            "priority_updates",
        ],
    },
    "team": {
        "label": "Team / Enterprise",
        "features": [
            "hybrid_rag",
            "onnx_reranker",
            "multi_workspace",
            "batch_extract",
            "finetune_export",
            "audit_view",
            "audit_compliance_export",
            "vertical_templates_pro",
            "priority_updates",
            "multi_seat",
            "custom_branding",
            "sso_ready",
        ],
    },
}

VERTICAL_TEMPLATES: dict[str, dict[str, Any]] = {
    "general": {
        "id": "general",
        "name": "General Technical Assistant",
        "category": "Core",
        "tier": "community",
        "description": "Balanced citation-first retrieval for specs, handbooks, and internal docs.",
        "system_prompt_addendum": "",
        "extract_fields": ["title", "effective_date", "key_limits", "owner"],
        "extract_instructions": "Extract exact values and units as written in the source document.",
        "sample_prompts": [
            "Summarize the key architecture limits and service SLAs across the workspace.",
            "List any error codes and their recovery actions.",
            "Compare configuration defaults against recommended production values.",
        ],
    },
    "engineering": {
        "id": "engineering",
        "name": "Engineering & Hardware Specs",
        "category": "Technical",
        "tier": "community",
        "description": "Prioritizes tolerances, pinouts, SLAs, error codes, and exact SI units.",
        "system_prompt_addendum": (
            "Domain focus (Engineering): Preserve exact numeric tolerances, SI units, "
            "part numbers, timing budgets, and error codes verbatim. Flag any conflicting "
            "revisions across documents."
        ),
        "extract_fields": [
            "component",
            "operating_voltage_or_temp",
            "max_throughput_or_limit",
            "latency_sla",
            "error_codes",
        ],
        "extract_instructions": "Include exact units (ms, MB, V, C, req/s) and note if values are nominal or max.",
        "sample_prompts": [
            "List every payload size limit, timeout, and retry backoff across the spec.",
            "Extract all error codes (ERR-*) and exact remediation steps.",
            "Check whether retention or throughput constraints differ across tiers.",
        ],
    },
    "legal": {
        "id": "legal",
        "name": "Legal & Contract Review",
        "category": "Legal",
        "tier": "pro",
        "description": "Highlights governing law, liability caps, termination notice, and DPAs.",
        "system_prompt_addendum": (
            "Domain focus (Legal): Quote defined terms, liability caps, notice periods, "
            "indemnities, and governing law clauses verbatim before summarizing. Never infer "
            "legal obligations absent from the text."
        ),
        "extract_fields": [
            "parties",
            "effective_date",
            "term_and_renewal",
            "termination_notice_days",
            "liability_cap",
            "governing_law",
        ],
        "extract_instructions": "Quote clause numbers or sections when present; mark 'Not specified' if absent.",
        "sample_prompts": [
            "Extract governing law, liability cap, and auto-renewal notice windows.",
            "Identify any IP ownership, confidentiality exceptions, or non-compete clauses.",
            "List all SLA credits or breach remedies defined in the agreement.",
        ],
    },
    "financial": {
        "id": "financial",
        "name": "Financial Filings & Audit",
        "category": "Finance",
        "tier": "pro",
        "description": "Structured extraction for revenue, EBITDA, debt covenants, and guidance.",
        "system_prompt_addendum": (
            "Domain focus (Financial): Preserve fiscal periods, currency codes, basis points, "
            "GAAP vs. non-GAAP labels, and covenant ratios verbatim. Double-check totals "
            "with `run_python_calc` when comparing periods."
        ),
        "extract_fields": [
            "entity_and_period",
            "revenue",
            "operating_income_or_ebitda",
            "cash_and_debt",
            "risk_factors",
        ],
        "extract_instructions": "Keep exact currency units ($M, $B, EUR) and fiscal quarter/year labels.",
        "sample_prompts": [
            "Compare revenue, gross margin, and free cash flow across the last two periods.",
            "Summarize debt maturities, interest rates, and financial covenants.",
            "List material risk factors and regulatory contingencies disclosed.",
        ],
    },
    "medical": {
        "id": "medical",
        "name": "Clinical & Medical Protocols",
        "category": "Healthcare",
        "tier": "pro",
        "description": "Extracts trial endpoints, dosing criteria, contraindications, and SOPs.",
        "system_prompt_addendum": (
            "Domain focus (Clinical/Medical): Report inclusion/exclusion criteria, dosing "
            "schedules, adverse-event thresholds, and protocol deviations strictly from text "
            "with zero clinical extrapolation."
        ),
        "extract_fields": [
            "protocol_or_study_id",
            "population_criteria",
            "intervention_and_dosage",
            "primary_endpoint",
            "contraindications",
        ],
        "extract_instructions": "Preserve exact dosages (mg/kg, schedules) and trial phase identifiers.",
        "sample_prompts": [
            "Summarize primary and secondary study endpoints and sample sizes.",
            "Extract all exclusion criteria and grade >=3 adverse-event rules.",
            "Compare protocol v1 vs. amendment dosing modifications.",
        ],
    },
}


def list_templates() -> list[dict[str, Any]]:
    """Return all vertical domain templates in stable display order."""
    return [dict(v) for v in VERTICAL_TEMPLATES.values()]


def get_template(template_id: str | None) -> dict[str, Any]:
    """Return a vertical domain template by ID, falling back to 'general'."""
    key = (template_id or "general").strip().lower()
    return dict(VERTICAL_TEMPLATES.get(key, VERTICAL_TEMPLATES["general"]))


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64u_decode(token: str) -> bytes:
    padding = "=" * (-len(token) % 4)
    return base64.urlsafe_b64decode(token + padding)


def generate_license_keypair() -> dict[str, str]:
    """Generate a raw 32-byte URL-safe base64 Ed25519 (private, public) keypair."""
    priv = Ed25519PrivateKey.generate()
    priv_raw = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return {
        "private_key": _b64u_encode(priv_raw),
        "public_key": _b64u_encode(pub_raw),
    }


def _load_public_key(public_key: str | None = None) -> Ed25519PublicKey:
    b64 = (public_key or os.getenv("RAG_LICENSE_PUBLIC_KEY") or DEFAULT_PUBLIC_KEY_B64).strip()
    raw = _b64u_decode(b64)
    if len(raw) != 32:
        raise ValueError("Ed25519 public key must be 32 raw bytes.")
    return Ed25519PublicKey.from_public_bytes(raw)


def _load_private_key(private_key: str | None = None) -> Ed25519PrivateKey:
    b64 = (private_key or os.getenv("NULLIS_LICENSE_PRIVATE_KEY") or "").strip()
    if not b64:
        raise ValueError(
            "Ed25519 private signing key required (pass private_key or set NULLIS_LICENSE_PRIVATE_KEY)."
        )
    raw = _b64u_decode(b64)
    if len(raw) != 32:
        raise ValueError("Ed25519 private key must be 32 raw bytes.")
    return Ed25519PrivateKey.from_private_bytes(raw)


def issue_license_key(
    org: str,
    *,
    tier: str = "pro",
    seats: int = 1,
    expires: str | None = None,
    private_key: str | None = None,
) -> str:
    """Create an asymmetrically signed offline license key (`NULLIS2.<payload>.<ed25519_sig>`)."""
    norm_tier = tier.strip().lower()
    if norm_tier not in LICENSE_TIERS:
        raise ValueError(f"Unknown license tier {tier!r}; choose from {list(LICENSE_TIERS)}")
    priv = _load_private_key(private_key)
    payload = {
        "org": org.strip() or "Licensed Organization",
        "tier": norm_tier,
        "seats": max(1, int(seats)),
        "expires": expires.strip() if expires else None,
        "issued_at": datetime.now(timezone.utc).date().isoformat(),
    }
    raw_json = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    encoded = _b64u_encode(raw_json)
    signing_input = f"{_LICENSE_PREFIX}.{encoded}".encode("ascii")
    sig_bytes = priv.sign(signing_input)
    return f"{_LICENSE_PREFIX}.{encoded}.{_b64u_encode(sig_bytes)}"


def _community_response(
    *,
    valid: bool,
    error: str | None = None,
    org: str = "",
    seats: int = 1,
    expires: str | None = None,
) -> dict[str, Any]:
    return {
        "valid": valid,
        "tier": "community",
        "label": LICENSE_TIERS["community"]["label"],
        "org": org,
        "seats": seats,
        "expires": expires,
        "features": list(LICENSE_TIERS["community"]["features"]),
        "algorithm": "Ed25519",
        "error": error,
    }


def verify_license_key(
    key: str,
    *,
    public_key: str | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Verify an Ed25519-signed offline license key using only the embedded public key."""
    cleaned = key.strip()
    if not cleaned:
        return _community_response(valid=True, org="Open Source Community")

    parts = cleaned.split(".")
    if len(parts) != 3:
        return _community_response(
            valid=False,
            error="Invalid license key format (expected NULLIS2.<payload>.<sig>).",
        )
    prefix, encoded, sig_token = parts
    if prefix in _LEGACY_SYMMETRIC_PREFIXES:
        return _community_response(
            valid=False,
            error="Legacy symmetric HMAC license keys are disabled for security. Request an Ed25519 NULLIS2 key.",
        )
    if prefix != _LICENSE_PREFIX:
        return _community_response(
            valid=False,
            error="Invalid license key prefix (expected NULLIS2).",
        )

    try:
        pub = _load_public_key(public_key)
        sig_bytes = _b64u_decode(sig_token)
        signing_input = f"{prefix}.{encoded}".encode("ascii")
        pub.verify(sig_bytes, signing_input)
    except (InvalidSignature, ValueError, Exception):
        return _community_response(
            valid=False,
            error="Ed25519 license signature verification failed.",
        )

    try:
        payload = json.loads(_b64u_decode(encoded).decode("utf-8"))
    except Exception:
        return _community_response(valid=False, error="Corrupted license payload.")

    tier = str(payload.get("tier") or "pro").lower()
    if tier not in LICENSE_TIERS:
        tier = "pro"
    expires = payload.get("expires")
    if expires:
        try:
            exp_date = date.fromisoformat(str(expires))
        except ValueError:
            return _community_response(
                valid=False,
                org=str(payload.get("org") or ""),
                expires=str(expires),
                error="Invalid license expiration date.",
            )
        ref_today = today or datetime.now(timezone.utc).date()
        if ref_today > exp_date:
            return _community_response(
                valid=False,
                org=str(payload.get("org") or ""),
                seats=int(payload.get("seats") or 1),
                expires=str(expires),
                error=f"License expired on {expires}.",
            )

    return {
        "valid": True,
        "tier": tier,
        "label": LICENSE_TIERS[tier]["label"],
        "org": str(payload.get("org") or "Licensed User"),
        "seats": max(1, int(payload.get("seats") or 1)),
        "expires": expires,
        "features": list(LICENSE_TIERS[tier]["features"]),
        "algorithm": "Ed25519",
        "error": None,
    }


def _compute_entry_hash(
    prev_hash: str,
    timestamp: str,
    action: str,
    workspace: str,
    actor: str,
    details_json: str,
) -> str:
    canonical = f"{prev_hash}|{timestamp}|{action}|{workspace}|{actor}|{details_json}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AuditLog:
    """Tamper-evident SHA-256 hash-chained SQLite audit log for compliance & teams."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                workspace TEXT NOT NULL,
                actor TEXT NOT NULL,
                details_json TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def record(
        self,
        action: str,
        *,
        workspace: str = "default",
        actor: str = "local_user",
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ts = datetime.now(timezone.utc).isoformat()
        details_json = json.dumps(details or {}, sort_keys=True, ensure_ascii=False)
        row = self.conn.execute(
            "SELECT entry_hash FROM audit_events ORDER BY id DESC LIMIT 1"
        ).fetchone()
        prev_hash = str(row["entry_hash"]) if row else GENESIS_HASH
        entry_hash = _compute_entry_hash(
            prev_hash, ts, action, workspace, actor, details_json
        )
        cur = self.conn.execute(
            """
            INSERT INTO audit_events (
                timestamp, action, workspace, actor, details_json, prev_hash, entry_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, action, workspace, actor, details_json, prev_hash, entry_hash),
        )
        self.conn.commit()
        return {
            "id": int(cur.lastrowid),
            "timestamp": ts,
            "action": action,
            "workspace": workspace,
            "actor": actor,
            "details": details or {},
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
        }

    def list_events(
        self,
        limit: int = 100,
        *,
        action: str | None = None,
        workspace: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if action:
            clauses.append("action = ?")
            params.append(action)
        if workspace:
            clauses.append("workspace = ?")
            params.append(workspace)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        rows = self.conn.execute(
            f"SELECT * FROM audit_events {where} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                details = json.loads(r["details_json"])
            except json.JSONDecodeError:
                details = {}
            out.append(
                {
                    "id": int(r["id"]),
                    "timestamp": r["timestamp"],
                    "action": r["action"],
                    "workspace": r["workspace"],
                    "actor": r["actor"],
                    "details": details,
                    "prev_hash": r["prev_hash"],
                    "entry_hash": r["entry_hash"],
                }
            )
        return out

    def verify_chain(self) -> dict[str, Any]:
        """Recompute every entry hash in order and detect any chain break or row tampering."""
        rows = self.conn.execute("SELECT * FROM audit_events ORDER BY id ASC").fetchall()
        expected_prev = GENESIS_HASH
        for r in rows:
            if r["prev_hash"] != expected_prev:
                return {
                    "valid": False,
                    "total_events": len(rows),
                    "broken_at_id": int(r["id"]),
                    "latest_hash": str(rows[-1]["entry_hash"]) if rows else GENESIS_HASH,
                }
            recomputed = _compute_entry_hash(
                r["prev_hash"],
                r["timestamp"],
                r["action"],
                r["workspace"],
                r["actor"],
                r["details_json"],
            )
            if not hmac.compare_digest(recomputed, r["entry_hash"]):
                return {
                    "valid": False,
                    "total_events": len(rows),
                    "broken_at_id": int(r["id"]),
                    "latest_hash": str(rows[-1]["entry_hash"]) if rows else GENESIS_HASH,
                }
            expected_prev = str(r["entry_hash"])

        return {
            "valid": True,
            "total_events": len(rows),
            "broken_at_id": None,
            "latest_hash": expected_prev,
        }

    def export_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            ["id", "timestamp", "action", "workspace", "actor", "details_json", "prev_hash", "entry_hash"]
        )
        rows = self.conn.execute("SELECT * FROM audit_events ORDER BY id ASC").fetchall()
        for r in rows:
            writer.writerow(
                [
                    r["id"],
                    r["timestamp"],
                    r["action"],
                    r["workspace"],
                    r["actor"],
                    r["details_json"],
                    r["prev_hash"],
                    r["entry_hash"],
                ]
            )
        return buf.getvalue()

    def export_json(self) -> str:
        rows = self.conn.execute("SELECT * FROM audit_events ORDER BY id ASC").fetchall()
        events = []
        for r in rows:
            try:
                details = json.loads(r["details_json"])
            except json.JSONDecodeError:
                details = {}
            events.append(
                {
                    "id": int(r["id"]),
                    "timestamp": r["timestamp"],
                    "action": r["action"],
                    "workspace": r["workspace"],
                    "actor": r["actor"],
                    "details": details,
                    "prev_hash": r["prev_hash"],
                    "entry_hash": r["entry_hash"],
                }
            )
        payload = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "integrity": self.verify_chain(),
            "events": events,
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)
