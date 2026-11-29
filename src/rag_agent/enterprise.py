"""Community enterprise features (audit chain, core domain templates) + Pro plugin hooks."""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from rag_agent.plugins import ProFeatureRequiredError, get_pro_plugin

GENESIS_HASH = "0" * 64
_AUDIT_LOCK = threading.Lock()

COMMUNITY_FEATURES: list[str] = [
    "hybrid_rag",
    "onnx_reranker",
    "multi_workspace",
    "batch_extract",
    "finetune_export",
    "audit_view",
]

COMMUNITY_TEMPLATES: dict[str, dict[str, Any]] = {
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
}

# Backwards-compatible alias for Community templates included in the Apache-2.0 repository.
VERTICAL_TEMPLATES: dict[str, dict[str, Any]] = COMMUNITY_TEMPLATES


def verify_license_key(
    key: str,
    *,
    public_key: str | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Verify a commercial license via the Nullis Pro plugin, or return Community status."""
    plugin = get_pro_plugin()
    if plugin is not None and callable(getattr(plugin, "verify_license", None)):
        res = dict(plugin.verify_license(key, public_key=public_key, today=today))
        res["pro_installed"] = True
        return res

    cleaned = key.strip()
    if not cleaned:
        return {
            "valid": True,
            "tier": "community",
            "label": "Community (Apache-2.0)",
            "org": "Open Source Community",
            "seats": 1,
            "expires": None,
            "features": list(COMMUNITY_FEATURES),
            "algorithm": "none",
            "pro_installed": False,
            "error": None,
        }

    return {
        "valid": False,
        "tier": "community",
        "label": "Community (Apache-2.0)",
        "org": "",
        "seats": 1,
        "expires": None,
        "features": list(COMMUNITY_FEATURES),
        "algorithm": "none",
        "pro_installed": False,
        "error": "Nullis Pro plugin is not installed. Install Nullis Pro to activate a commercial license.",
    }


def has_pro_feature(feature: str, license_key: str = "") -> bool:
    """Return True only when the Pro plugin is installed and an active key enables `feature`."""
    plugin = get_pro_plugin()
    if plugin is None:
        return False
    return bool(plugin.has_feature(feature, license_key))


def list_templates(license_key: str = "") -> list[dict[str, Any]]:
    """Return Community templates plus any Pro domain packs supplied by the Pro plugin."""
    items = [dict(v, locked=False) for v in COMMUNITY_TEMPLATES.values()]
    plugin = get_pro_plugin()
    if plugin is not None:
        unlocked = has_pro_feature("vertical_templates_pro", license_key)
        for tmpl in plugin.list_pro_templates():
            items.append(dict(tmpl, locked=not unlocked))
    return items


def get_template(
    template_id: str | None,
    *,
    license_key: str = "",
    enforce_license: bool = False,
) -> dict[str, Any]:
    """Return a permitted template by ID, raising ProFeatureRequiredError if locked when enforced."""
    key = (template_id or "general").strip().lower()
    if key in COMMUNITY_TEMPLATES:
        return dict(COMMUNITY_TEMPLATES[key], locked=False)

    plugin = get_pro_plugin()
    if plugin is not None:
        for tmpl in plugin.list_pro_templates():
            if str(tmpl.get("id", "")).strip().lower() == key:
                if has_pro_feature("vertical_templates_pro", license_key):
                    return dict(tmpl, locked=False)
                if enforce_license:
                    raise ProFeatureRequiredError(
                        f"Template '{key}' requires an active Nullis Pro or Team license."
                    )
                return dict(COMMUNITY_TEMPLATES["general"], locked=False)

    return dict(COMMUNITY_TEMPLATES["general"], locked=False)


def export_audit_log_report(
    audit_log: "AuditLog",
    fmt: str,
    *,
    license_key: str = "",
) -> str:
    """Export compliance audit logs via the Pro plugin after license verification."""
    norm_fmt = fmt.strip().lower()
    if norm_fmt not in {"csv", "json"}:
        raise ValueError("format must be csv or json")
    plugin = get_pro_plugin()
    if plugin is None:
        raise ProFeatureRequiredError(
            "Audit compliance export requires the Nullis Pro plugin."
        )
    if not plugin.has_feature("audit_compliance_export", license_key):
        raise ProFeatureRequiredError(
            "Audit compliance export requires an active Nullis Pro or Team license."
        )
    if norm_fmt == "csv":
        return str(plugin.export_audit_csv(audit_log))
    return str(plugin.export_audit_json(audit_log))


def generate_license_keypair() -> dict[str, str]:
    """Delegate Ed25519 keypair generation to the commercial Pro package."""
    plugin = get_pro_plugin()
    if plugin is None:
        raise ProFeatureRequiredError(
            "License key generation requires the Nullis Pro package."
        )
    return dict(plugin.generate_keypair())


def issue_license_key(
    org: str,
    *,
    tier: str = "pro",
    seats: int = 1,
    expires: str | None = None,
    private_key: str | None = None,
) -> str:
    """Delegate Ed25519 license signing to the commercial Pro package."""
    plugin = get_pro_plugin()
    if plugin is None:
        raise ProFeatureRequiredError(
            "License key issuance requires the Nullis Pro package."
        )
    return str(
        plugin.issue_license(
            org,
            tier=tier,
            seats=seats,
            expires=expires,
            private_key=private_key,
        )
    )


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
    """Tamper-evident SHA-256 hash-chained SQLite audit log (local viewing & verification)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA busy_timeout=5000;")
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
        with _AUDIT_LOCK:
            try:
                if not self.conn.in_transaction:
                    self.conn.execute("BEGIN IMMEDIATE")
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
            except Exception:
                try:
                    self.conn.rollback()
                except Exception:
                    pass
                raise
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

    def iter_events_asc(self) -> list[dict[str, Any]]:
        """Return all audit rows ordered chronologically for authorized Pro exporters."""
        rows = self.conn.execute("SELECT * FROM audit_events ORDER BY id ASC").fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                details = json.loads(r["details_json"])
            except json.JSONDecodeError:
                details = {}
            out.append(
                {
                    "id": int(r["id"]),
                    "timestamp": str(r["timestamp"]),
                    "action": str(r["action"]),
                    "workspace": str(r["workspace"]),
                    "actor": str(r["actor"]),
                    "details": details,
                    "details_json": str(r["details_json"]),
                    "prev_hash": str(r["prev_hash"]),
                    "entry_hash": str(r["entry_hash"]),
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
