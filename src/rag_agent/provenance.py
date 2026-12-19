"""EU AI Act Article 50 Ed25519 export provenance, verifier, and assessor Output Path Map."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)
from docx import Document

from rag_agent.config import RagConfig, default_data_root, is_packaged_windows_app
from rag_agent.store import HybridStore

PROVENANCE_SCHEMA = "nullis.eu-ai-act.art50.v1"
PROVENANCE_PREFIX = "NULLIS_PROVENANCE:"
_MD_COMMENT_RE_FMT = r"\n*<!--\s*NULLIS_PROVENANCE:(\{.*?\})\s*-->\s*$"


def _canonical_text(text: str) -> str:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def _canonical_payload_bytes(payload: dict[str, Any]) -> bytes:
    cleaned = {k: v for k, v in payload.items() if k != "signature_b64"}
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def load_or_create_provenance_keypair(
    key_dir: Path | None = None,
) -> tuple[Ed25519PrivateKey, str]:
    """Load or generate a local 32-byte Ed25519 signing key for tamper-evident exports."""
    base_dir = Path(key_dir) if key_dir is not None else default_data_root()
    base_dir.mkdir(parents=True, exist_ok=True)
    key_path = base_dir / "provenance_ed25519.key"

    if key_path.is_file():
        raw = key_path.read_bytes()
        if len(raw) == 32:
            priv = Ed25519PrivateKey.from_private_bytes(raw)
        else:
            priv = Ed25519PrivateKey.generate()
    else:
        priv = Ed25519PrivateKey.generate()
        raw_priv = priv.private_bytes(
            encoding=Encoding.Raw,
            format=PrivateFormat.Raw,
            encryption_algorithm=NoEncryption(),
        )
        if os.name == "nt":
            key_path.write_bytes(raw_priv)
        else:
            try:
                os.chmod(base_dir, 0o700)
            except OSError:
                pass
            fd = os.open(str(key_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(raw_priv)
            try:
                os.chmod(key_path, 0o600)
            except OSError:
                pass

    pub_raw = priv.public_key().public_bytes(encoding=Encoding.Raw, format=PublicFormat.Raw)
    return priv, base64.urlsafe_b64encode(pub_raw).decode("ascii").rstrip("=")


def sign_provenance_manifest(
    *,
    content_text: str,
    workspace: str = "default",
    model: str = "",
    source_hashes: dict[str, str] | None = None,
    citefix_support_rate: float | None = None,
    model_sha256: str = "",
    private_key: Ed25519PrivateKey | None = None,
    key_dir: Path | None = None,
) -> dict[str, Any]:
    """Create and Ed25519-sign an EU AI Act Article 50 provenance manifest."""
    if private_key is not None:
        priv = private_key
        pub_raw = priv.public_key().public_bytes(encoding=Encoding.Raw, format=PublicFormat.Raw)
        pub_b64 = base64.urlsafe_b64encode(pub_raw).decode("ascii").rstrip("=")
    else:
        priv, pub_b64 = load_or_create_provenance_keypair(key_dir=key_dir)

    content_hash = hashlib.sha256(_canonical_text(content_text).encode("utf-8")).hexdigest()
    manifest: dict[str, Any] = {
        "schema": PROVENANCE_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "workspace": str(workspace or "default"),
        "model": str(model or ""),
        "model_sha256": str(model_sha256 or ""),
        "source_hashes": dict(sorted((source_hashes or {}).items())),
        "citefix_support_rate": round(float(citefix_support_rate), 4)
        if citefix_support_rate is not None
        else None,
        "content_sha256": content_hash,
        "public_key_b64": pub_b64,
    }
    sig = priv.sign(_canonical_payload_bytes(manifest))
    manifest["signature_b64"] = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return manifest


def _b64_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def verify_provenance_manifest(
    manifest: dict[str, Any],
    *,
    content_text: str | None = None,
) -> dict[str, Any]:
    """Verify Ed25519 signature and optional content SHA-256 hash on a provenance manifest."""
    if not isinstance(manifest, dict) or not manifest.get("public_key_b64") or not manifest.get("signature_b64"):
        return {
            "valid": False,
            "signature_valid": False,
            "content_hash_valid": None,
            "reason": "Missing signature or public_key_b64 in provenance manifest.",
            "manifest": manifest,
        }

    sig_valid = False
    try:
        pub = Ed25519PublicKey.from_public_bytes(_b64_decode(str(manifest["public_key_b64"])))
        sig = _b64_decode(str(manifest["signature_b64"]))
        pub.verify(sig, _canonical_payload_bytes(manifest))
        sig_valid = True
    except (InvalidSignature, ValueError, TypeError):
        sig_valid = False

    hash_valid: bool | None = None
    if content_text is not None:
        expected = hashlib.sha256(_canonical_text(content_text).encode("utf-8")).hexdigest()
        hash_valid = expected == str(manifest.get("content_sha256") or "")

    overall = sig_valid and (hash_valid is not False)
    if overall:
        reason = "Ed25519 signature and content SHA-256 verified."
    elif not sig_valid:
        reason = "Invalid Ed25519 signature (manifest tampered or malformed)."
    else:
        reason = "Document content hash mismatch (exported content was modified after signing)."

    return {
        "valid": overall,
        "signature_valid": sig_valid,
        "content_hash_valid": hash_valid,
        "reason": reason,
        "manifest": manifest,
    }


def verify_exported_file(path: Path) -> dict[str, Any]:
    """Verify an exported .md, .docx, or .pdf file's embedded EU AI Act Art. 50 provenance."""
    import re

    p = Path(path)
    if not p.is_file():
        return {
            "valid": False,
            "signature_valid": False,
            "content_hash_valid": None,
            "reason": f"File not found: {p}",
            "manifest": None,
        }

    suffix = p.suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        raw = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(_MD_COMMENT_RE_FMT, raw, flags=re.DOTALL)
        if not m:
            return {
                "valid": False,
                "signature_valid": False,
                "content_hash_valid": None,
                "reason": "No NULLIS_PROVENANCE marker found in Markdown export.",
                "manifest": None,
            }
        try:
            manifest = json.loads(m.group(1))
        except json.JSONDecodeError:
            return {
                "valid": False,
                "signature_valid": False,
                "content_hash_valid": None,
                "reason": "Malformed JSON in NULLIS_PROVENANCE comment.",
                "manifest": None,
            }
        body_text = raw[: m.start()]
        return verify_provenance_manifest(manifest, content_text=body_text)

    if suffix == ".docx":
        import zipfile

        manifest = None
        try:
            with zipfile.ZipFile(str(p), "r") as zf:
                if "customXml/nullis_provenance.json" in zf.namelist():
                    manifest = json.loads(zf.read("customXml/nullis_provenance.json").decode("utf-8"))
        except Exception:
            manifest = None

        doc = Document(str(p))
        if manifest is None:
            comments = str(doc.core_properties.comments or "")
            if not comments.startswith(PROVENANCE_PREFIX):
                return {
                    "valid": False,
                    "signature_valid": False,
                    "content_hash_valid": None,
                    "reason": "No NULLIS_PROVENANCE metadata found in DOCX package.",
                    "manifest": None,
                }
            try:
                manifest = json.loads(comments[len(PROVENANCE_PREFIX) :])
            except json.JSONDecodeError:
                return {
                    "valid": False,
                    "signature_valid": False,
                    "content_hash_valid": None,
                    "reason": "Malformed JSON in DOCX provenance metadata.",
                    "manifest": None,
                }
        body_text = "\n".join(par.text for par in doc.paragraphs)
        return verify_provenance_manifest(manifest, content_text=body_text)

    if suffix == ".pdf":
        pdf_doc = pymupdf.open(str(p))
        try:
            meta_kw = str((pdf_doc.metadata or {}).get("keywords") or "")
            if PROVENANCE_PREFIX not in meta_kw:
                return {
                    "valid": False,
                    "signature_valid": False,
                    "content_hash_valid": None,
                    "reason": "No NULLIS_PROVENANCE marker found in PDF metadata.",
                    "manifest": None,
                }
            raw_json = meta_kw.split(PROVENANCE_PREFIX, 1)[1].strip()
            try:
                manifest = json.loads(raw_json)
            except json.JSONDecodeError:
                return {
                    "valid": False,
                    "signature_valid": False,
                    "content_hash_valid": None,
                    "reason": "Malformed JSON in PDF metadata provenance.",
                    "manifest": None,
                }
            body_text = "\n".join(page.get_text("text") for page in pdf_doc)
            return verify_provenance_manifest(manifest, content_text=body_text)
        finally:
            pdf_doc.close()

    return {
        "valid": False,
        "signature_valid": False,
        "content_hash_valid": None,
        "reason": f"Unsupported file extension '{suffix}' for verify-export.",
        "manifest": None,
    }


def build_output_path_map(
    config: RagConfig,
    store: HybridStore | None = None,
) -> dict[str, Any]:
    """Generate an EU AI Act Article 50 Output Path Map for compliance assessors."""
    docs = store.list_documents() if store is not None else []
    return {
        "schema": "nullis.output-path-map.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "system": {
            "name": "Nullis",
            "provider": config.provider,
            "model": config.llm_model,
            "workspace": config.active_workspace,
            "packaged_store_mode": is_packaged_windows_app(),
            "local_only": config.provider in {"huggingface", "ollama"},
        },
        "source_corpus_count": len(docs),
        "outputs": [
            {
                "channel": "markdown_export",
                "format": ".md",
                "machine_marking": f"HTML comment ({PROVENANCE_PREFIX}{{...}}) with Ed25519 + SHA-256",
                "visible_disclosure": "Optional Article 50(4) AI-Assisted CiteFix footer",
            },
            {
                "channel": "docx_export",
                "format": ".docx",
                "machine_marking": f"OOXML core_properties.comments ({PROVENANCE_PREFIX}{{...}}) with Ed25519 + SHA-256",
                "visible_disclosure": "Optional Article 50(4) compliance banner & footer",
            },
            {
                "channel": "pdf_export",
                "format": ".pdf",
                "machine_marking": f"PDF Keywords/XMP ({PROVENANCE_PREFIX}{{...}}) with Ed25519 + SHA-256",
                "visible_disclosure": "Optional Article 50(4) compliance header & footer",
            },
            {
                "channel": "reconcile_and_audit",
                "format": ".json / .csv",
                "machine_marking": "SHA-256 hash-chained audit.db ledger + signed JSON verification",
                "visible_disclosure": "Explicit confidence & reconciliation state badges",
            },
        ],
        "verification_note": (
            "Local Ed25519 signatures deliver immediate organizational tamper-evidence verified offline "
            "via `nullis verify-export <file>`. Full cross-organization C2PA Trust List CA validation "
            "requires an organizational C2PA X.509 certificate chain."
        ),
    }
