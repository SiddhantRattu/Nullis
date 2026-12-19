"""FastAPI application exposing Nullis (Local Hybrid RAG & Agentic Loop) over localhost:8420."""

from __future__ import annotations

import asyncio
import base64
import hmac
import io
import json
import os
import re
import sys
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
import httpx
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    import ollama as _ollama_mod
    _OLLAMA_EXC: tuple[type[BaseException], ...] = (_ollama_mod.ResponseError,)
except Exception:  # pragma: no cover
    _OLLAMA_EXC = ()

_PROVIDER_EXC: tuple[type[BaseException], ...] = (
    ConnectionError,
    TimeoutError,
    RuntimeError,
    OSError,
    httpx.HTTPError,
    *_OLLAMA_EXC,
)


def _restore_hook_text(text: str, hook_meta: Any) -> str:
    vault = hook_meta.get("vault") if isinstance(hook_meta, dict) else None
    restore_fn = getattr(vault, "restore", None)
    if callable(restore_fn) and text:
        res = restore_fn(text)
        if isinstance(res, dict):
            if res.get("ok") and "text" in res:
                return str(res["text"])
            if "restored_text" in res:
                return str(res["restored_text"])
    return text

from rag_agent import __version__, win_integration
from rag_agent.agent import serialize_sources, strip_decorative_emojis
from rag_agent.citefix import (
    NeuralSpanVerifier,
    calibrate_trust_score,
    get_neural_span_verifier,
    verify_citations,
)
from rag_agent.config import (
    build_general_mode_defaults,
    is_packaged_windows_app,
    resolve_bundled_eval_dir,
    resolve_hf_models_dir,
    resolve_hf_runtime_dir,
)
from rag_agent.embeddings import DEFAULT_ONNX_EMBED_MODEL, ONNX_EMBED_PRESETS
from rag_agent.enterprise import (
    export_audit_log_report,
    get_template,
    list_templates,
    verify_license_key,
)
from rag_agent.eval import (
    list_pillar_benchmarks,
    run_evaluation,
    run_four_pillar_benchmark,
    run_self_contained_eval,
)
from rag_agent.export import export_thread_docx, export_thread_markdown, export_thread_pdf
from rag_agent.extractor import batch_extract
from rag_agent.finetune import build_finetune_bundle_zip, collect_training_data
from rag_agent.geo_reference import format_lookup_block
from rag_agent.ingestion import SUPPORTED_EXTENSIONS, extract_pages, sync_paths
from rag_agent.duckdb_tool import list_workspace_tables
from rag_agent.research import (
    ResearchPlan,
    cancel_research_run,
    clear_research_run,
    generate_research_plan,
    register_research_run,
    run_research_stream,
)
from rag_agent.model_hub import (
    CURATED_HF_MODELS,
    build_catalog,
    get_hf_download_manager,
    list_installed_models,
    list_repo_gguf_files,
    load_models_catalog,
    load_models_catalog_payload,
    recommended_llama_backend,
    refresh_catalog_from_url,
    safe_model_path,
    search_hf_gguf_models,
    select_brain_picks,
    verify_hf_token,
)
from rag_agent.pdf_inspector import get_rapidocr_engine, render_pdf_page_with_highlights
from rag_agent.provenance import build_output_path_map
from rag_agent.plugins import (
    ProFeatureRequiredError,
    get_active_policy_overrides,
    get_plugin_ui_modules,
    is_pro_plugin_installed,
    register_plugin_routes,
    run_before_export,
    run_before_llm_request,
)
from rag_agent.providers import create_provider
from rag_agent.providers.hf_local import find_llama_server_binary, get_llama_server_manager
from rag_agent.providers.ollama_provider import OllamaProvider
from rag_agent.server.hardware import (
    inspect_hardware,
    launch_ollama_background,
    provision_ollama_kv_cache,
)
from rag_agent.server.runtime import ServerRuntime
from rag_agent.server.watcher import FolderWatcherManager
from rag_agent.settings import (
    SETTINGS_KEYS,
    load_user_settings,
    reset_user_settings,
    save_user_settings,
    set_user_setting,
    update_user_settings,
)
from rag_agent.store import EmbeddingMismatchError
from rag_agent.updater import check_for_updates
from rag_agent.workspaces import WorkspaceManager, normalize_workspace_name


class ProviderTestRequest(BaseModel):
    provider: str | None = None
    ollama_host: str | None = None
    openai_base_url: str | None = None
    openai_api_key: str | None = None
    magnitude_base_url: str | None = None
    magnitude_api_key: str | None = None


class ProviderReconnectRequest(BaseModel):
    auto_start: bool = True
    wait_seconds: float = Field(default=12.0, ge=0.5, le=20.0)


class HFDownloadRequest(BaseModel):
    model_id: str | None = None
    repo_id: str | None = None
    filename: str | None = None


class HFActivateRequest(BaseModel):
    filename: str
    start_server: bool = True


class HFRuntimeInstallRequest(BaseModel):
    backend: str = "auto"
    force: bool = False


class HFTokenUpdateRequest(BaseModel):
    token: str = ""
    verify: bool = True


class WorkspaceCreateRequest(BaseModel):
    name: str


class WatchFolderRequest(BaseModel):
    folder: str


class SyncRequest(BaseModel):
    paths: list[str] | None = None
    force: bool = False
    prune: bool = True
    ocr: bool | None = None
    vision: bool | None = None
    contextual: bool | None = None


class SearchRequest(BaseModel):
    query: str
    workspace: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class ChatRequest(BaseModel):
    question: str = ""
    thread_id: str | None = None
    workspace: str | None = None
    history: list[dict[str, str]] | None = None
    provider: str | None = None
    model: str | None = None
    rag_mode: str | None = None
    assistant_mode: str = "rag"
    think: bool | None = None
    web_search: bool | None = None
    attachments: list[dict[str, Any]] | None = None
    doc_ids: list[str] | None = None


class ResearchPlanRequest(BaseModel):
    question: str = ""
    thread_id: str | None = None
    workspace: str | None = None
    history: list[dict[str, str]] | None = None
    provider: str | None = None
    model: str | None = None
    depth: str = "standard"
    web_search: bool | None = None
    attachments: list[dict[str, Any]] | None = None
    doc_ids: list[str] | None = None


class ResearchStreamRequest(BaseModel):
    question: str = ""
    plan: dict[str, Any] = Field(default_factory=dict)
    run_id: str | None = None
    thread_id: str | None = None
    workspace: str | None = None
    history: list[dict[str, str]] | None = None
    provider: str | None = None
    model: str | None = None
    depth: str = "standard"
    think: bool | None = None
    web_search: bool | None = None
    attachments: list[dict[str, Any]] | None = None
    doc_ids: list[str] | None = None
    findings: list[dict[str, Any]] | None = None
    custom_instruction: str = ""


class MemoryCreateRequest(BaseModel):
    content: str
    category: str = "general"
    key: str = ""
    enabled: bool = True


class MemoryUpdateRequest(BaseModel):
    content: str | None = None
    category: str | None = None
    key: str | None = None
    enabled: bool | None = None


class ThreadCreateRequest(BaseModel):
    title: str = "New Chat"
    workspace: str | None = None
    model: str | None = None


class ThreadRenameRequest(BaseModel):
    title: str


class BookmarkRequest(BaseModel):
    bookmarked: bool | None = None


class FeedbackRequest(BaseModel):
    rating: int
    corrected_answer: str = ""
    note: str = ""


class ExtractRequest(BaseModel):
    workspace: str | None = None
    fields: list[str]
    instructions: str = ""
    doc_ids: list[str] | None = None
    provider: str | None = None
    model: str | None = None


class FinetuneExportRequest(BaseModel):
    mode: str = "grpo"
    base_model: str = "unsloth/Qwen3-4B-unsloth-bnb-4bit"
    include_high_conf_traces: bool = False


class EvalRequest(BaseModel):
    eval_file: str | None = None
    questions: list[dict[str, Any]] | None = None
    workspace: str | None = None
    compare_baseline: bool = False
    provider: str | None = None
    model: str | None = None
    rag_mode: str | None = None
    think: bool | None = None


class KVCacheProvisionRequest(BaseModel):
    kv_cache_type: str = "q8_0"


class PullModelRequest(BaseModel):
    model: str


class IntegrationUpdateRequest(BaseModel):
    context_menu: bool | None = None
    autostart: bool | None = None


class TemplateActivateRequest(BaseModel):
    template_id: str


class LicenseActivateRequest(BaseModel):
    license_key: str = ""


class CiteVerifyRequest(BaseModel):
    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)


class VerifySpansRequest(BaseModel):
    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    model: str = NeuralSpanVerifier.DEFAULT_MODEL
    allow_download: bool = False
    threshold: float = 0.5


class PillarEvalRequest(BaseModel):
    pillars: list[str] | None = None
    compare_baseline: bool = False


class HFCatalogRefreshRequest(BaseModel):
    url: str | None = None


def _model_present(target: str, available: list[str]) -> bool:
    if target in available:
        return True
    if ":" not in target and f"{target}:latest" in available:
        return True
    if target.endswith(":latest") and target[:-7] in available:
        return True
    return False


def _hf_model_cached(model_id: str) -> bool:
    import os

    from rag_agent.reranker import resolved_repo_id

    hub_cache = os.getenv("HUGGINGFACE_HUB_CACHE")
    if hub_cache:
        base = Path(hub_cache)
    else:
        hf_home = Path(os.getenv("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
        base = hf_home / "hub"
    target_repo = resolved_repo_id(model_id)
    slug = f"models--{target_repo.replace('/', '--')}"
    return (base / slug).exists()


def _sse_frame(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _effective_settings_payload(runtime: ServerRuntime) -> dict[str, Any]:
    cfg = runtime.load_config()
    persisted = load_user_settings(cfg.config_file)
    policy = get_active_policy_overrides(cfg)
    effective: dict[str, Any] = {}
    for key in SETTINGS_KEYS:
        val = getattr(cfg, key)
        if key in {"openai_api_key", "magnitude_api_key", "hf_token", "license_key"} and val:
            effective[key] = "***set***"
        else:
            effective[key] = val
    return {
        "config_file": str(cfg.config_file),
        "effective": effective,
        "persisted_keys": sorted(persisted.keys()),
        "policy_locked_keys": sorted(policy["locked_settings"].keys()),
        "policy_allowed_models": list(policy["allowed_models"]),
        "policy_source": policy["source"],
    }


_VAULT_LOCKED_PREFIXES: tuple[str, ...] = (
    "/api/workspaces",
    "/api/onboarding/init-samples",
    "/api/onboarding/proof-tour",
    "/api/onboarding/geo-samples",
    "/api/threads",
    "/api/bookmarks",
    "/api/messages",
    "/api/memory",
    "/api/search",
    "/api/extract",
    "/api/compliance",
    "/api/audit",
    "/api/eval",
    "/api/finetune",
    "/api/traces",
)

CHAT_ATTACHMENT_IMG_EXTS: set[str] = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
CHAT_ATTACHMENT_TEXT_EXTS: set[str] = {
    ".md", ".txt", ".csv", ".tsv", ".geojson", ".json", ".yaml", ".yml", ".xml", ".cdl", ".log",
    ".py", ".r", ".rmd", ".qml", ".prj", ".wkt", ".js", ".ts", ".html", ".css", ".sql",
}
CHAT_ATTACHMENT_DOC_EXTS: set[str] = set(SUPPORTED_EXTENSIONS) | CHAT_ATTACHMENT_TEXT_EXTS
_MAX_CHAT_ATT_FILES: int = 10
_MAX_CHAT_ATT_BYTES: int = 20 * 1024 * 1024  # 20 MB per attachment
_MAX_CHAT_ATT_CHARS: int = 24_000

_ALLOWED_HOSTS: set[str] = {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}
_ALLOWED_ORIGIN_HOSTS: set[str] = {"127.0.0.1", "localhost", "::1", "[::1]", "tauri.localhost"}
_MAX_UPLOAD_BYTES: int = 200 * 1024 * 1024  # 200 MB per file
_WINDOWS_RESERVED_NAMES: set[str] = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_WINDOWS_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*]')


def _validate_upload_filename(raw_filename: str | None, *, fallback: str = "") -> str:
    """Extract basename and reject control, reserved, or Windows-invalid filename characters."""
    normalized = str(raw_filename or "").replace("\\", "/")
    name = Path(normalized).name or fallback
    if not name:
        return ""
    if (
        name in {".", ".."}
        or any(ord(ch) < 32 for ch in name)
        or _WINDOWS_INVALID_FILENAME_RE.search(name) is not None
        or name.endswith((" ", "."))
        or Path(name).stem.upper() in _WINDOWS_RESERVED_NAMES
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid or reserved filename '{name}'.",
        )
    return name


def _extract_host_name(host_header: str) -> str:
    raw = (host_header or "").strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        return raw[: end + 1] if end != -1 else raw
    return raw.split(":", 1)[0]


def _extract_host_and_port(host_header: str) -> tuple[str, int | None]:
    raw = (host_header or "").strip().lower()
    if not raw:
        return "", None
    if raw.startswith("["):
        end = raw.find("]")
        host = raw[: end + 1] if end != -1 else raw
        rest = raw[end + 1 :] if end != -1 else ""
        if rest.startswith(":") and rest[1:].isdigit():
            return host, int(rest[1:])
        return host, None
    if ":" in raw:
        h, p = raw.rsplit(":", 1)
        if p.isdigit():
            return h, int(p)
    return raw, None


def _is_trusted_origin(origin: str, request_host: str = "") -> bool:
    try:
        parsed = urlparse(origin.strip())
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https", "tauri"} or host not in _ALLOWED_ORIGIN_HOSTS:
        return False
    if host == "tauri.localhost":
        return True
    dev_cors = os.getenv("NULLIS_DEV_CORS", "").strip().lower() in {"1", "true", "yes"}
    origin_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if dev_cors and origin_port in {3000, 5173}:
        return True
    req_host, req_port = _extract_host_and_port(request_host)
    if not req_host or req_host == "testserver":
        return origin_port in {8420, 80, 443}
    effective_req_port = req_port or (443 if parsed.scheme == "https" else 80)
    return origin_port == effective_req_port


def _sanitize_export_slug(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "")).strip("._")
    return cleaned or "export"


def _normalize_ws_or_400(raw: str | None) -> str | None:
    if not raw:
        return None
    try:
        return normalize_workspace_name(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

_VAULT_LOCKED_DOC_REPLY = (
    "I cannot access your documents right now because your Encrypted Local Vault is locked. "
    "Unlock your vault in **Pro Suite** to search or analyze workspace files, or switch to "
    "**General** mode to keep chatting with Nullis while your documents stay encrypted."
)


def _format_chat_attachments(
    attachments: list[dict[str, Any]] | None,
    *,
    vision_supported: bool,
) -> tuple[str, list[str], list[str]]:
    """Build prompt text context, base64 image payloads, and display names for chat attachments."""
    blocks: list[str] = []
    images_b64: list[str] = []
    names: list[str] = []
    for item in attachments or []:
        if not isinstance(item, dict):
            continue
        fname = str(item.get("filename") or "attachment").strip() or "attachment"
        kind = str(item.get("kind") or "document").strip().lower()
        names.append(fname)
        if kind == "image":
            ocr_txt = str(item.get("ocr_text") or "").strip()
            b64 = str(item.get("image_b64") or "").strip()
            if b64.startswith("data:") and ";base64," in b64:
                b64 = b64.split(";base64,", 1)[1]
            if vision_supported and b64:
                images_b64.append(b64)
            img_lines = [f"[Attached Image: {fname}]"]
            if ocr_txt:
                img_lines.append(f"Extracted text (OCR):\n{ocr_txt[:_MAX_CHAT_ATT_CHARS]}")
            elif not vision_supported:
                img_lines.append(
                    "(No text was detected by local OCR, and the active model does not support direct image input; "
                    "select a vision-capable model or describe the image.)"
                )
            img_lines.append("[/Attached Image]")
            blocks.append("\n".join(img_lines))
        else:
            txt = str(item.get("text") or "").strip()
            if len(txt) > _MAX_CHAT_ATT_CHARS:
                txt = txt[:_MAX_CHAT_ATT_CHARS] + "\n...[truncated]..."
            blocks.append(f"[Attached File: {fname}]\n{txt or '(empty file)'}\n[/Attached File]")
    return "\n\n".join(blocks), images_b64, names


def _build_locked_general_messages(
    question: str,
    history: list[dict[str, str]] | None = None,
    *,
    attachment_context: str = "",
    images: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build chat messages for General Nullis conversation while documents remain sealed."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are Nullis, a helpful local-first AI assistant. "
                f"Current date: {today_str}. "
                "Do not use emojis or decorative unicode icons in headings, lists, or prose (unless explicitly requested). "
                "Note: the user's Encrypted Local Vault is currently locked, so if they ask "
                "you to read or search indexed workspace documents, politely inform them that you cannot "
                "access their vault until it is unlocked."
            ),
        }
    ]
    for item in history or []:
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "")
        if role in {"user", "assistant"} and content:
            msgs.append({"role": role, "content": content})
    parts = [p for p in (str(attachment_context or "").strip(), str(question or "").strip()) if p]
    user_msg: dict[str, Any] = {"role": "user", "content": "\n\n".join(parts)}
    clean_imgs = [str(im).strip() for im in (images or []) if str(im or "").strip()]
    if clean_imgs:
        user_msg["images"] = clean_imgs
    msgs.append(user_msg)
    return msgs


def _is_vault_locked(index_dir: Path) -> bool:
    """Return True if an encrypted Nullis Pro vault currently holds sealed files (fail closed)."""
    root = Path(index_dir)
    meta_file = root / "vault_meta.json"
    if any(root.rglob("*.db.nlsv")):
        return True
    if not meta_file.exists():
        return False
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        return bool(meta.get("sealed_files"))
    except Exception:
        return True


def create_app(
    runtime: ServerRuntime | None = None,
    *,
    enable_watcher: bool = True,
) -> FastAPI:
    """Create the FastAPI app for Nullis."""
    rt = runtime or ServerRuntime()

    def _record_audit(
        action: str,
        *,
        workspace: str = "default",
        details: dict[str, Any] | None = None,
    ) -> None:
        audit_log = None
        try:
            cfg = rt.load_config()
            if _is_vault_locked(cfg.index_dir):
                return
            audit_log = rt.open_audit_log(cfg)
            audit_log.record(action, workspace=workspace, details=details)
        except Exception:
            pass
        finally:
            if audit_log is not None:
                audit_log.close()

    def _watcher_sync_cb(workspace: str, folders: list[Path]) -> dict[str, Any]:
        if _is_vault_locked(rt.load_config().index_dir):
            return {"indexed": 0, "skipped": 0, "deleted": 0, "total_chunks": 0, "vault_locked": True}
        res = rt.sync_workspace(workspace, folders, force=False, prune=True)
        return asdict(res)

    watcher = FolderWatcherManager(sync_callback=_watcher_sync_cb)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        app_instance.state.runtime = rt
        app_instance.state.watcher = watcher
        if enable_watcher:
            cfg = rt.load_config()
            watcher.start(cfg.watched_folders)
        try:
            yield
        finally:
            watcher.stop()
            try:
                rt.close()
            except Exception:
                pass
            try:
                get_llama_server_manager().stop()
            except Exception:
                pass
            if enable_watcher:
                try:
                    cfg_shutdown = rt.load_config()
                    if (Path(cfg_shutdown.index_dir) / "vault_meta.json").exists() and not _is_vault_locked(cfg_shutdown.index_dir):
                        from nullis_pro.vault import VaultManager

                        vst_shutdown = VaultManager.vault_status(cfg_shutdown.index_dir)
                        if vst_shutdown.get("initialized") and vst_shutdown.get("unlocked"):
                            VaultManager.lock_vault(cfg_shutdown.index_dir)
                except Exception:
                    pass

    app = FastAPI(
        title="Nullis API",
        version=__version__,
        description="Nullis — Local Hybrid RAG (Ollama / OpenAI-compatible + BM25 + ONNX Reranker) API.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def localhost_security_guard(request: Request, call_next):
        api_token = (os.getenv("RAG_API_TOKEN") or os.getenv("NULLIS_API_TOKEN") or "").strip()
        host = request.headers.get("host") or ""
        if host and _extract_host_name(host) not in _ALLOWED_HOSTS and not api_token:
            return JSONResponse(status_code=403, content={"detail": "Forbidden Host header."})

        if api_token and request.url.path.startswith("/api/") and request.url.path != "/api/health":
            if request.method != "OPTIONS":
                auth_hdr = (request.headers.get("authorization") or "").strip()
                x_tok = (request.headers.get("x-nullis-token") or "").strip()
                presented = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else x_tok
                if not presented or not hmac.compare_digest(presented, api_token):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Missing or invalid API token."},
                    )

        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin and not _is_trusted_origin(origin, request_host=host):
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Cross-origin mutating request blocked."},
                )
            sec_fetch_site = request.headers.get("sec-fetch-site")
            if sec_fetch_site and sec_fetch_site.strip().lower() == "cross-site":
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Cross-site mutating request blocked."},
                )
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    @app.middleware("http")
    async def vault_lock_guard(request: Request, call_next):
        path = request.url.path
        if any(path == p or path.startswith(p + "/") for p in _VAULT_LOCKED_PREFIXES):
            if _is_vault_locked(rt.load_config().index_dir):
                return JSONResponse(
                    status_code=423,
                    content={
                        "detail": "Encrypted Vault is locked. Unlock your vault in Pro Suite to access workspaces, documents, and chats.",
                        "vault_locked": True,
                    },
                )
        return await call_next(request)

    cors_origins = [
        "http://127.0.0.1:8420",
        "http://localhost:8420",
        "tauri://localhost",
        "http://tauri.localhost",
        "https://tauri.localhost",
    ]
    if os.getenv("NULLIS_DEV_CORS", "").strip().lower() in {"1", "true", "yes"}:
        cors_origins.extend(
            [
                "http://127.0.0.1:5173",
                "http://localhost:5173",
                "http://127.0.0.1:3000",
                "http://localhost:3000",
            ]
        )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    ui_candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        ui_candidates.append(Path(str(meipass)) / "rag_agent" / "ui")
    ui_candidates.append(Path(__file__).resolve().parent.parent / "ui")
    ui_dir = next((p for p in ui_candidates if p.exists()), ui_candidates[-1])
    if ui_dir.exists():
        app.mount("/static", StaticFiles(directory=str(ui_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def desktop_ui_root():
        index_file = ui_dir / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Desktop UI assets not found.")
        return FileResponse(index_file)

    # ---- Health, Hardware & Traces ----

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        cfg = rt.load_config()
        locked = _is_vault_locked(cfg.index_dir)
        policy = get_active_policy_overrides(cfg)
        ws_locked = "enable_web_search" in set(policy.get("locked_settings", {}).keys())
        if locked:
            return {
                "status": "ok",
                "version": __version__,
                "provider": cfg.provider,
                "llm_model": cfg.llm_model,
                "embed_provider": cfg.embed_provider,
                "embed_model": cfg.embed_model,
                "embed_device": cfg.embed_device,
                "reranker_model": cfg.reranker_model,
                "ocr_engine": cfg.ocr_engine,
                "ocr_model": cfg.ocr_model,
                "active_workspace": cfg.active_workspace,
                "doc_count": 0,
                "chunk_count": 0,
                "vector_backend": "locked",
                "lexical_backend": "locked",
                "watcher_active": watcher.status()["active"],
                "ui_mode": cfg.ui_mode,
                "rag_mode": cfg.rag_mode,
                "think": cfg.think,
                "enable_web_search": bool(cfg.enable_web_search),
                "enable_nullis_geo": bool(cfg.enable_nullis_geo),
                "geo_engine_mode": str(getattr(cfg, "geo_engine_mode", "auto") or "auto"),
                "web_search_locked": ws_locked,
                "vault_locked": True,
            }

        ws_mgr = WorkspaceManager(cfg.index_dir)
        store = ws_mgr.open_store(cfg.active_workspace)
        try:
            doc_count = len(store.list_documents())
            chunk_count = store.total_chunks()
            vector_backend = store.vector_backend
            lexical_backend = store.lexical_backend
        finally:
            store.close()
        return {
            "status": "ok",
            "version": __version__,
            "provider": cfg.provider,
            "llm_model": cfg.llm_model,
            "embed_provider": cfg.embed_provider,
            "embed_model": cfg.embed_model,
            "embed_device": cfg.embed_device,
            "reranker_model": cfg.reranker_model,
            "ocr_engine": cfg.ocr_engine,
            "ocr_model": cfg.ocr_model,
            "active_workspace": cfg.active_workspace,
            "doc_count": doc_count,
            "chunk_count": chunk_count,
            "vector_backend": vector_backend,
            "lexical_backend": lexical_backend,
            "watcher_active": watcher.status()["active"],
            "ui_mode": cfg.ui_mode,
            "rag_mode": cfg.rag_mode,
            "think": cfg.think,
            "enable_web_search": bool(cfg.enable_web_search),
            "enable_nullis_geo": bool(cfg.enable_nullis_geo),
            "geo_engine_mode": str(getattr(cfg, "geo_engine_mode", "auto") or "auto"),
            "web_search_locked": ws_locked,
            "vault_locked": False,
        }

    @app.get("/api/hardware")
    def hardware() -> dict[str, Any]:
        return inspect_hardware()

    @app.post("/api/hardware/enable-kv-cache")
    def enable_kv_cache_endpoint(req: KVCacheProvisionRequest) -> dict[str, Any]:
        try:
            res = provision_ollama_kv_cache(req.kv_cache_type)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _record_audit("kv_cache_provision", details={"kv_cache_type": res["kv_cache_type"]})
        return res

    @app.get("/api/plugins")
    def plugin_capabilities() -> dict[str, Any]:
        cfg = rt.load_config()
        lic = verify_license_key(cfg.license_key)
        tier = str(lic.get("tier") or "community").lower()
        return {
            "pro_installed": is_pro_plugin_installed(),
            "pro_active": bool(lic.get("valid")) and tier in {"pro", "team", "enterprise"},
            "license_tier": tier,
            "ui_mode": cfg.ui_mode,
            "enable_nullis_geo": bool(cfg.enable_nullis_geo),
            "geo_engine_mode": str(getattr(cfg, "geo_engine_mode", "auto") or "auto"),
            "ui_modules": get_plugin_ui_modules(),
            "policy": get_active_policy_overrides(cfg),
        }

    @app.get("/api/geo/status")
    def geo_status() -> dict[str, Any]:
        cfg = rt.load_config()
        return rt.get_geo_status(cfg)

    @app.get("/api/geo/lookup")
    def geo_lookup(
        q: str = Query(..., min_length=1),
        limit: int = Query(3, ge=1, le=10),
    ) -> dict[str, Any]:
        cfg = rt.load_config()
        ref_store = rt.get_geo_reference_store(cfg)
        ready = ref_store.is_ready()
        if not ready:
            return {
                "query": q,
                "ready": False,
                "db_path": str(ref_store.db_path),
                "hits": [],
                "latency_ms": 0.0,
                "formatted": "",
            }
        res = ref_store.lookup_with_timing(q, limit=limit)
        hits = list(res.get("hits") or [])
        return {
            "query": q,
            "ready": True,
            "db_path": str(ref_store.db_path),
            "hits": hits,
            "latency_ms": float(res.get("latency_ms") or 0.0),
            "formatted": format_lookup_block(hits, max_chars=900),
        }

    @app.get("/api/onboarding")
    def onboarding_status() -> dict[str, Any]:
        cfg = rt.load_config()
        if _is_vault_locked(cfg.index_dir):
            doc_count = 0
        else:
            store = rt.open_store(cfg, cfg.active_workspace)
            try:
                doc_count = len(store.list_documents())
            finally:
                store.close()

        provider_ok = False
        model_names: list[str] = []
        llm_provider = rt.create_provider(cfg)
        try:
            model_names = [m.name for m in llm_provider.list_models(include_capabilities=False)]
            provider_ok = True
        except Exception:
            provider_ok = False
        finally:
            close_fn = getattr(llm_provider, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        has_llm = _model_present(cfg.llm_model, model_names) if provider_ok else False
        using_onnx_embed = (
            cfg.embed_provider.strip().lower() == "onnx"
            or cfg.embed_model.strip() in ONNX_EMBED_PRESETS
        )
        if using_onnx_embed:
            has_embed = True
        elif cfg.provider == "ollama":
            has_embed = bool(provider_ok and _model_present(cfg.embed_model, model_names))
        elif cfg.embed_provider.strip().lower() == "ollama":
            ollama_emb_prov = OllamaProvider(host=cfg.ollama_host)
            try:
                ollama_names = [
                    m.name
                    for m in ollama_emb_prov.list_models(
                        include_capabilities=False
                    )
                ]
                has_embed = _model_present(cfg.embed_model, ollama_names)
            except Exception:
                has_embed = False
            finally:
                try:
                    ollama_emb_prov.close()
                except Exception:
                    pass
        else:
            has_embed = provider_ok
        reranker_cached = _hf_model_cached(cfg.reranker_model)
        needs_onboarding = not (provider_ok and has_llm and has_embed)
        return {
            "needs_onboarding": needs_onboarding,
            "provider": cfg.provider,
            "provider_ok": provider_ok,
            "llm_model": cfg.llm_model,
            "has_llm_model": has_llm,
            "embed_model": cfg.embed_model,
            "has_embed_model": has_embed,
            "reranker_model": cfg.reranker_model,
            "reranker_cached": reranker_cached,
            "active_workspace": cfg.active_workspace,
            "has_documents": doc_count > 0,
            "doc_count": doc_count,
            "vault_locked": _is_vault_locked(cfg.index_dir),
        }

    @app.post("/api/onboarding/pull-model")
    def onboarding_pull_model(req: PullModelRequest) -> dict[str, Any]:
        import ollama

        model_name = str(req.model or "").strip()
        if not model_name:
            raise HTTPException(status_code=400, detail="Model name is required.")
        cfg = rt.load_config()
        allowed_models = get_active_policy_overrides(cfg).get("allowed_models") or []
        if allowed_models and model_name not in allowed_models:
            raise HTTPException(
                status_code=403,
                detail=f"Model '{model_name}' is not permitted by IT policy allowed_models.",
            )
        if cfg.provider != "ollama":
            raise HTTPException(
                status_code=400,
                detail="Pulling models is only supported when provider is 'ollama'.",
            )
        try:
            ollama.Client(host=cfg.ollama_host).pull(model_name, stream=False)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to pull '{model_name}': {exc}") from exc
        return {"ok": True, "model": model_name}

    @app.post("/api/onboarding/init-samples")
    def onboarding_init_samples() -> dict[str, Any]:
        from rag_agent.sample_data import generate_sample_pdfs

        cfg = rt.load_config()
        samples_dir = cfg.index_dir.parent / "data" / "samples"
        created = generate_sample_pdfs(samples_dir)
        try:
            res = rt.sync_workspace(
                cfg.active_workspace, created, force=False, prune=False
            )
        except EmbeddingMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "ok": True,
            "workspace": cfg.active_workspace,
            "files": [str(p) for p in created],
            "sync": asdict(res),
        }

    @app.post("/api/onboarding/proof-tour")
    def onboarding_proof_tour() -> dict[str, Any]:
        from rag_agent.sample_data import generate_proof_tour_samples

        cfg = rt.load_config()
        samples_dir = cfg.index_dir.parent / "data" / "samples" / "proof_tour"
        created = generate_proof_tour_samples(samples_dir)
        try:
            res = rt.sync_workspace(
                cfg.active_workspace, created, force=False, prune=False
            )
        except EmbeddingMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "ok": True,
            "workspace": cfg.active_workspace,
            "files": [str(p) for p in created],
            "sync": asdict(res),
            "suggested_questions": [
                "What are the monthly rent, security deposit, pet fee, and notice period in sample_apartment_lease.pdf?",
                "How much total actual spending appears in sample_household_budget.csv by category?",
            ],
        }

    @app.post("/api/onboarding/geo-samples")
    def onboarding_geo_samples() -> dict[str, Any]:
        from rag_agent.sample_data import generate_geo_sample_workspace

        cfg = rt.load_config()
        samples_dir = cfg.index_dir.parent / "data" / "samples" / "geo_lab"
        created = generate_geo_sample_workspace(samples_dir)
        try:
            res = rt.sync_workspace(
                cfg.active_workspace, created, force=False, prune=False
            )
        except EmbeddingMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "ok": True,
            "workspace": cfg.active_workspace,
            "files": [str(p) for p in created],
            "sync": asdict(res),
            "suggested_questions": [
                "What CRS/EPSG codes, CF-1.8 rules, and -9999 sentinel policies are defined in watershed_field_report.pdf?",
                "Compute mean discharge_m3s per station_id in usgs_sensor_stream.csv ignoring -9999 sentinels.",
            ],
        }

    @app.get("/api/traces")
    def traces(limit: int = Query(default=20, ge=1, le=200)) -> dict[str, Any]:
        cfg = rt.load_config()
        trace_path = cfg.logs_dir / "traces.jsonl"
        if not trace_path.exists():
            return {"traces": []}
        lines = trace_path.read_text(encoding="utf-8", errors="replace").splitlines()
        recent: list[dict[str, Any]] = []
        for line in reversed(lines[-limit:]):
            if not line.strip():
                continue
            try:
                recent.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return {"traces": recent}

    # ---- Models & Providers ----

    @app.get("/api/models")
    def list_models(
        provider: str | None = None,
        include_capabilities: bool = True,
    ) -> dict[str, Any]:
        cfg = rt.load_config(provider=provider)
        llm_provider = rt.create_provider(cfg)
        try:
            items = llm_provider.list_models(include_capabilities=include_capabilities)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to query models from provider '{cfg.provider}': {exc}",
            ) from exc
        finally:
            close_fn = getattr(llm_provider, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        return {
            "provider": cfg.provider,
            "active_model": cfg.llm_model,
            "models": [
                {
                    "name": m.name,
                    "provider": m.provider,
                    "size_bytes": m.size_bytes,
                    "capabilities": asdict(m.capabilities) if m.capabilities else None,
                }
                for m in items
            ],
        }

    @app.get("/api/providers/status")
    def provider_status() -> dict[str, Any]:
        cfg = rt.load_config()
        llm_provider = rt.create_provider(cfg)
        t0 = time.perf_counter()
        try:
            models = llm_provider.list_models(include_capabilities=False)
            return {
                "ok": True,
                "provider": cfg.provider,
                "model_count": len(models),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": cfg.provider,
                "model_count": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(exc),
            }
        finally:
            close_fn = getattr(llm_provider, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    @app.get("/api/providers/magnitude/status")
    def magnitude_provider_status() -> dict[str, Any]:
        cfg = rt.load_config()
        base_url = str(
            getattr(cfg, "magnitude_base_url", "http://127.0.0.1:10100/inference/v1")
            or "http://127.0.0.1:10100/inference/v1"
        ).strip().rstrip("/")
        api_key = str(getattr(cfg, "magnitude_api_key", "") or "")
        active = str(cfg.provider or "").strip().lower() == "magnitude"
        probe_url = base_url
        parsed = urlparse(probe_url)
        if (parsed.hostname or "").lower() == "localhost":
            probe_url = probe_url.replace("://localhost", "://127.0.0.1", 1)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            with httpx.Client(timeout=0.6, trust_env=False, headers=headers) as client:
                resp = client.get(f"{probe_url}/models")
                resp.raise_for_status()
                data = resp.json().get("data") or []
                models = [
                    str(entry.get("id") or "")
                    for entry in data
                    if isinstance(entry, dict) and str(entry.get("id") or "").strip()
                ]
            return {
                "ok": True,
                "active": active,
                "base_url": base_url,
                "has_api_key": bool(api_key),
                "model_count": len(models),
                "models": models[:25],
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "active": active,
                "base_url": base_url,
                "has_api_key": bool(api_key),
                "model_count": 0,
                "models": [],
                "error": str(exc),
            }

    @app.post("/api/providers/test")
    def test_provider(req: ProviderTestRequest) -> dict[str, Any]:
        for raw_url_label, raw_url_val in (
            ("openai_base_url", req.openai_base_url),
            ("magnitude_base_url", req.magnitude_base_url),
            ("ollama_host", req.ollama_host),
        ):
            if raw_url_val is not None and str(raw_url_val).strip():
                p_url = urlparse(str(raw_url_val).strip())
                if p_url.scheme.lower() not in {"http", "https"} or not p_url.hostname:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Invalid {raw_url_label}: must use http:// or https:// with a valid host.",
                    )
                try:
                    from rag_agent.settings import _validate_service_url

                    _validate_service_url(raw_url_val, field_name=raw_url_label, allow_empty=True)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
        base_cfg = rt.load_config()
        effective_api_key = req.openai_api_key
        if (
            req.openai_base_url is not None
            and req.openai_api_key is None
            and req.openai_base_url.strip().rstrip("/") != base_cfg.openai_base_url.strip().rstrip("/")
        ):
            effective_api_key = ""
        effective_magnitude_api_key = req.magnitude_api_key
        if (
            req.magnitude_base_url is not None
            and req.magnitude_api_key is None
            and req.magnitude_base_url.strip().rstrip("/") != base_cfg.magnitude_base_url.strip().rstrip("/")
        ):
            effective_magnitude_api_key = ""
        cfg = rt.load_config(
            provider=req.provider,
            ollama_host=req.ollama_host,
            openai_base_url=req.openai_base_url,
            openai_api_key=effective_api_key,
            magnitude_base_url=req.magnitude_base_url,
            magnitude_api_key=effective_magnitude_api_key,
        )
        t0 = time.perf_counter()
        llm_provider = None
        try:
            llm_provider = (
                rt.create_provider(cfg)
                if req.provider is None
                and req.ollama_host is None
                and req.openai_base_url is None
                and req.openai_api_key is None
                and req.magnitude_base_url is None
                and req.magnitude_api_key is None
                else create_provider(cfg)
            )
            models = llm_provider.list_models(include_capabilities=False)
            return {
                "ok": True,
                "provider": cfg.provider,
                "model_count": len(models),
                "models": [m.name for m in models],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": cfg.provider,
                "model_count": 0,
                "models": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(exc),
            }
        finally:
            close_fn = getattr(llm_provider, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    @app.post("/api/providers/reconnect")
    def reconnect_provider(
        req: ProviderReconnectRequest | None = None,
    ) -> dict[str, Any]:
        opts = req or ProviderReconnectRequest()
        cfg = rt.load_config()
        llm_provider = rt.create_provider(cfg)
        t0 = time.perf_counter()
        last_exc: Exception | None = None
        try:
            if cfg.provider == "huggingface":
                models_dir = resolve_hf_models_dir(cfg)
                runtime_dir = resolve_hf_runtime_dir()
                mgr = get_llama_server_manager()
                try:
                    models = llm_provider.list_models(include_capabilities=False)
                    if opts.auto_start:
                        target_path = None
                        if cfg.llm_model.lower().endswith(".gguf"):
                            try:
                                cand = safe_model_path(models_dir, cfg.llm_model)
                                if cand.is_file():
                                    target_path = cand
                            except ValueError:
                                target_path = None
                        if target_path is None and models:
                            target_path = models_dir / models[0].name
                        if target_path is None:
                            return {
                                "ok": False,
                                "provider": cfg.provider,
                                "started_ollama": False,
                                "model_count": 0,
                                "models": [],
                                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                                "error": "No Hugging Face .gguf models are installed yet.",
                            }
                        mgr.ensure_running(
                            target_path,
                            num_ctx=cfg.num_ctx,
                            n_gpu_layers=cfg.hf_n_gpu_layers,
                            runtime_dir=runtime_dir,
                        )
                    return {
                        "ok": True,
                        "provider": cfg.provider,
                        "started_ollama": False,
                        "model_count": len(models),
                        "models": [m.name for m in models],
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "error": None,
                    }
                except Exception as exc:
                    return {
                        "ok": False,
                        "provider": cfg.provider,
                        "started_ollama": False,
                        "model_count": 0,
                        "models": [],
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "error": str(exc),
                    }

            try:
                models = llm_provider.list_models(include_capabilities=False)
                return {
                    "ok": True,
                    "provider": cfg.provider,
                    "started_ollama": False,
                    "model_count": len(models),
                    "models": [m.name for m in models],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "error": None,
                }
            except Exception as exc:
                last_exc = exc

            started = False
            if cfg.provider == "ollama" and opts.auto_start:
                started = launch_ollama_background()
                tried_gui_fallback = False
                if not started and os.name == "nt":
                    tried_gui_fallback = True
                    started = launch_ollama_background(prefer_gui=True)
                if started:
                    deadline = time.perf_counter() + float(opts.wait_seconds)
                    halfway = time.perf_counter() + (float(opts.wait_seconds) / 2.0)
                    while True:
                        time.sleep(0.4)
                        try:
                            models = llm_provider.list_models(include_capabilities=False)
                            return {
                                "ok": True,
                                "provider": cfg.provider,
                                "started_ollama": True,
                                "model_count": len(models),
                                "models": [m.name for m in models],
                                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                                "error": None,
                            }
                        except Exception as poll_exc:
                            last_exc = poll_exc
                        if os.name == "nt" and not tried_gui_fallback and time.perf_counter() >= halfway:
                            tried_gui_fallback = True
                            if launch_ollama_background(prefer_gui=True):
                                started = True
                        if time.perf_counter() >= deadline:
                            break

            return {
                "ok": False,
                "provider": cfg.provider,
                "started_ollama": started,
                "model_count": 0,
                "models": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(last_exc) if last_exc is not None else "Provider unreachable.",
            }
        finally:
            close_fn = getattr(llm_provider, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    # ---- Built-in Hugging Face Model Hub & Managed llama-server ----

    @app.get("/api/hf/catalog")
    def hf_catalog() -> dict[str, Any]:
        cfg = rt.load_config()
        models_dir = resolve_hf_models_dir(cfg)
        runtime_dir = resolve_hf_runtime_dir()
        hw = inspect_hardware()
        installed = list_installed_models(models_dir)
        catalog_payload = load_models_catalog_payload(models_dir)
        catalog = build_catalog(
            models_dir,
            hw,
            active_provider=cfg.provider,
            active_model=cfg.llm_model,
        )
        return {
            "catalog": catalog,
            "apex_presets": catalog_payload.get("apex_presets") or [],
            "brain_picks": select_brain_picks(catalog, hw),
            "hardware_profile": (hw.get("guidance") or {}).get("hardware_profile"),
            "catalog_meta": {
                "schema_version": catalog_payload.get("schema_version", 1),
                "updated_at": catalog_payload.get("updated_at", ""),
                "source": catalog_payload.get("source", ""),
            },
            "installed_models": installed,
            "models_dir": str(models_dir),
            "runtime": get_llama_server_manager().status(runtime_dir),
            "recommended_backend": recommended_llama_backend(hw),
            "has_hf_token": bool(cfg.hf_token),
            "active_provider": cfg.provider,
            "active_model": cfg.llm_model,
            "jobs": get_hf_download_manager().list_jobs(),
        }

    @app.post("/api/hf/catalog/refresh")
    def hf_catalog_refresh(req: HFCatalogRefreshRequest | None = None) -> dict[str, Any]:
        cfg = rt.load_config()
        models_dir = resolve_hf_models_dir(cfg)
        url = (req.url or "").strip() if req else ""
        if url:
            try:
                res = refresh_catalog_from_url(models_dir, url)
                return {**res, "refreshed": True}
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Catalog update failed: {exc}") from exc
        payload = load_models_catalog_payload(models_dir)
        return {
            "ok": True,
            "refreshed": False,
            "count": len(payload.get("models") or []),
            "updated_at": payload.get("updated_at", ""),
            "source": payload.get("source", ""),
        }

    @app.get("/api/hf/search")
    def hf_search(
        q: str = Query(..., min_length=1),
        limit: int = Query(default=12, ge=1, le=30),
    ) -> dict[str, Any]:
        cfg = rt.load_config()
        try:
            results = search_hf_gguf_models(q, limit=limit, token=cfg.hf_token)
            return {"query": q, "results": results}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Hugging Face search failed: {exc}") from exc

    @app.get("/api/hf/repo-files")
    def hf_repo_files(repo_id: str = Query(...)) -> dict[str, Any]:
        cfg = rt.load_config()
        models_dir = resolve_hf_models_dir(cfg)
        hw = inspect_hardware()
        try:
            return list_repo_gguf_files(
                repo_id,
                models_dir=models_dir,
                hw=hw,
                active_provider=cfg.provider,
                active_model=cfg.llm_model,
                token=cfg.hf_token,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            msg = str(exc)
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in {401, 403} or "gated" in msg.lower() or "401" in msg or "403" in msg:
                raise HTTPException(
                    status_code=403,
                    detail=(
                        f"Access denied for '{repo_id}'. If this is a gated repository, "
                        "save a valid Hugging Face token above and accept the repository license on Hugging Face."
                    ),
                ) from exc
            if status == 404 or "404" in msg or "not found" in msg.lower():
                raise HTTPException(status_code=404, detail=f"Repository '{repo_id}' not found on Hugging Face.") from exc
            raise HTTPException(status_code=502, detail=f"Failed to list files for '{repo_id}': {msg}") from exc

    @app.post("/api/hf/token")
    def hf_set_token(req: HFTokenUpdateRequest) -> dict[str, Any]:
        cfg = rt.load_config()
        policy = get_active_policy_overrides(cfg)
        locked = policy["locked_settings"]
        token_val = req.token.strip()
        if "hf_token" in locked and token_val != locked["hf_token"]:
            raise HTTPException(status_code=403, detail="Setting 'hf_token' is locked by IT policy.")

        username = ""
        if token_val and req.verify:
            check = verify_hf_token(token_val)
            if not check.get("ok"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid Hugging Face token: {check.get('error') or 'verification failed'}",
                )
            username = str(check.get("username") or "")

        set_user_setting("hf_token", token_val, path=cfg.config_file)
        _record_audit("hf_token_update", details={"configured": bool(token_val), "verified": bool(req.verify)})
        return {"ok": True, "has_hf_token": bool(token_val), "username": username}

    @app.delete("/api/hf/token")
    def hf_clear_token() -> dict[str, Any]:
        cfg = rt.load_config()
        policy = get_active_policy_overrides(cfg)
        locked = policy["locked_settings"]
        if "hf_token" in locked and locked["hf_token"] != "":
            raise HTTPException(status_code=403, detail="Setting 'hf_token' is locked by IT policy.")
        set_user_setting("hf_token", "", path=cfg.config_file)
        _record_audit("hf_token_update", details={"configured": False})
        return {"ok": True, "has_hf_token": False}

    @app.get("/api/hf/models")
    def hf_list_models() -> dict[str, Any]:
        cfg = rt.load_config()
        models_dir = resolve_hf_models_dir(cfg)
        runtime_dir = resolve_hf_runtime_dir()
        return {
            "models": list_installed_models(models_dir),
            "models_dir": str(models_dir),
            "runtime": get_llama_server_manager().status(runtime_dir),
        }

    @app.post("/api/hf/runtime/install")
    def hf_install_runtime(req: HFRuntimeInstallRequest | None = None) -> dict[str, Any]:
        if is_packaged_windows_app():
            raise HTTPException(
                status_code=403,
                detail=(
                    "Runtime executable downloads are disabled in packaged Microsoft Store builds (Policy 10.2.3). "
                    "Use the bundled llama-server runtime or Ollama."
                ),
            )
        opts = req or HFRuntimeInstallRequest()
        norm_backend = str(opts.backend or "auto").strip().lower()
        if norm_backend not in {"auto", "cuda", "vulkan", "cpu", "metal"}:
            raise HTTPException(
                status_code=400,
                detail="backend must be 'auto', 'cuda', 'vulkan', 'cpu', or 'metal'.",
            )
        runtime_dir = resolve_hf_runtime_dir()
        mgr = get_llama_server_manager()
        if not opts.force and find_llama_server_binary(runtime_dir) is not None:
            return {"already_installed": True, "runtime": mgr.status(runtime_dir)}
        if opts.force:
            mgr.stop()
        hw = inspect_hardware()
        gpus = hw.get("gpus") or []
        has_nvidia = any(str(g.get("vendor") or "nvidia").lower() == "nvidia" for g in gpus)
        eff_backend = recommended_llama_backend(hw) if norm_backend == "auto" else norm_backend
        try:
            job = get_hf_download_manager().start_runtime_install(
                runtime_dir,
                has_gpu=has_nvidia,
                backend=eff_backend,
                force=opts.force,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"already_installed": False, "job_id": job["job_id"], "job": job}

    @app.post("/api/hf/runtime/stop")
    def hf_stop_runtime() -> dict[str, Any]:
        runtime_dir = resolve_hf_runtime_dir()
        mgr = get_llama_server_manager()
        mgr.stop()
        try:
            from rag_agent.providers.apex_onnx import get_apex_onnx_manager

            get_apex_onnx_manager().unload()
        except Exception:
            pass
        return {"ok": True, "runtime": mgr.status(runtime_dir)}

    @app.post("/api/hf/download")
    def hf_download_model(req: HFDownloadRequest) -> dict[str, Any]:
        cfg = rt.load_config()
        models_dir = resolve_hf_models_dir(cfg)
        repo_id = (req.repo_id or "").strip()
        filename = (req.filename or "").strip() or None
        model_id = (req.model_id or "").strip() or None
        mmproj_filename: str | None = None
        repo_path: str | None = None
        companion_files: list[str] | None = None
        if model_id:
            catalog_items = load_models_catalog(models_dir)
            match = next((m for m in catalog_items if m["id"] == model_id), None)
            if match is None:
                raise HTTPException(status_code=404, detail=f"Unknown curated model id '{model_id}'.")
            if match.get("status") == "in_training" or match.get("downloadable") is False:
                raise HTTPException(
                    status_code=400,
                    detail=f"Model '{match.get('name', model_id)}' is currently in training and not yet available for download.",
                )
            repo_id = match["repo_id"]
            filename = match["filename"]
            mmproj_filename = (match.get("mmproj_filename") or "").strip() or None
            repo_path = (match.get("repo_path") or "").strip() or None
            raw_companions = match.get("companion_files")
            if isinstance(raw_companions, list):
                companion_files = [str(cf).strip() for cf in raw_companions if str(cf or "").strip()]
        if not repo_id:
            raise HTTPException(status_code=400, detail="Specify model_id or repo_id.")
        try:
            job = get_hf_download_manager().start_model_download(
                models_dir,
                repo_id=repo_id,
                filename=filename,
                model_id=model_id,
                mmproj_filename=mmproj_filename,
                repo_path=repo_path,
                companion_files=companion_files,
                token=cfg.hf_token,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _record_audit("hf_model_download", details={"repo_id": repo_id, "filename": filename or ""})
        return {"job_id": job["job_id"], "job": job}

    @app.get("/api/hf/jobs")
    def hf_list_jobs() -> dict[str, Any]:
        return {"jobs": get_hf_download_manager().list_jobs()}

    @app.get("/api/hf/jobs/{job_id}")
    def hf_get_job(job_id: str) -> dict[str, Any]:
        job = get_hf_download_manager().get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Download job '{job_id}' not found.")
        return job

    @app.delete("/api/hf/jobs/{job_id}")
    def hf_cancel_job(job_id: str) -> dict[str, Any]:
        cancelled = get_hf_download_manager().cancel_job(job_id)
        if not cancelled:
            raise HTTPException(status_code=404, detail=f"Download job '{job_id}' not found.")
        return {"cancelled": True, "job_id": job_id}

    @app.post("/api/hf/activate")
    def hf_activate_model(req: HFActivateRequest) -> dict[str, Any]:
        cfg = rt.load_config()
        models_dir = resolve_hf_models_dir(cfg)
        runtime_dir = resolve_hf_runtime_dir()
        try:
            model_path = safe_model_path(models_dir, req.filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not model_path.is_file():
            raise HTTPException(status_code=404, detail=f"Model '{model_path.name}' is not downloaded yet.")

        policy = get_active_policy_overrides(cfg)
        locked = policy["locked_settings"]
        allowed_models = policy["allowed_models"]
        if "provider" in locked and locked["provider"] != "huggingface":
            raise HTTPException(
                status_code=403,
                detail="Setting 'provider' is locked by IT policy.",
            )
        if "llm_model" in locked and locked["llm_model"] != model_path.name:
            raise HTTPException(
                status_code=403,
                detail="Setting 'llm_model' is locked by IT policy.",
            )
        if allowed_models and model_path.name not in allowed_models:
            raise HTTPException(
                status_code=403,
                detail=f"Model '{model_path.name}' is not permitted by IT policy allowed_models.",
            )

        set_user_setting("provider", "huggingface", path=cfg.config_file)
        set_user_setting("llm_model", model_path.name, path=cfg.config_file)
        low_fname = model_path.name.lower()
        if ("nullis-geo-4b" in low_fname or low_fname.endswith(".onnx")) and "think" not in locked:
            set_user_setting("think", False, path=cfg.config_file)

        # Auto-configure zero-VRAM ONNX embeddings if embedder still points to offline Ollama on an empty workspace
        if (
            cfg.embed_provider.strip().lower() == "ollama"
            and cfg.embed_model.strip() not in ONNX_EMBED_PRESETS
            and "embed_provider" not in locked
            and "embed_model" not in locked
        ):
            ws_chunks = 0
            if not _is_vault_locked(cfg.index_dir):
                try:
                    ws_store = rt.open_store(cfg, cfg.active_workspace)
                    try:
                        ws_chunks = ws_store.total_chunks()
                    finally:
                        ws_store.close()
                except Exception:
                    ws_chunks = 0
            if ws_chunks == 0:
                ollama_ok = False
                ollama_chk = OllamaProvider(host=cfg.ollama_host)
                try:
                    ollama_chk.list_models(include_capabilities=False)
                    ollama_ok = True
                except Exception:
                    ollama_ok = False
                finally:
                    try:
                        ollama_chk.close()
                    except Exception:
                        pass
                if not ollama_ok:
                    update_user_settings(
                        {"embed_provider": "onnx", "embed_model": DEFAULT_ONNX_EMBED_MODEL},
                        path=cfg.config_file,
                    )

        _record_audit("hf_model_activate", details={"filename": model_path.name})

        mgr = get_llama_server_manager()
        is_onnx = model_path.suffix.lower() == ".onnx"
        server_started = False
        server_error: str | None = None
        if is_onnx:
            # Native in-process ONNX Runtime model: no llama-server binary needed.
            try:
                from rag_agent.providers.apex_onnx import resolve_apex_companion_paths

                _, tok_path = resolve_apex_companion_paths(model_path)
                if tok_path is None:
                    server_error = (
                        "Companion tokenizer JSON not found alongside ONNX weights. "
                        "Re-download the model in AI Models."
                    )
                else:
                    server_started = True
            except Exception as exc:
                server_error = str(exc)
        elif req.start_server and find_llama_server_binary(runtime_dir) is not None:
            try:
                mgr.ensure_running(
                    model_path,
                    num_ctx=cfg.num_ctx,
                    n_gpu_layers=cfg.hf_n_gpu_layers,
                    runtime_dir=runtime_dir,
                )
                server_started = True
            except Exception as exc:
                server_error = str(exc)

        return {
            "ok": True,
            "provider": "huggingface",
            "llm_model": model_path.name,
            "engine": "onnx" if is_onnx else "llama-server",
            "runtime": mgr.status(runtime_dir),
            "server_started": server_started,
            "server_error": server_error,
        }

    @app.delete("/api/hf/models/{filename:path}")
    def hf_delete_model(filename: str) -> dict[str, Any]:
        cfg = rt.load_config()
        models_dir = resolve_hf_models_dir(cfg)
        runtime_dir = resolve_hf_runtime_dir()
        try:
            target = safe_model_path(models_dir, filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Model '{target.name}' not found.")

        dl = get_hf_download_manager()
        for job in dl.list_jobs():
            if (
                job.get("kind") == "model"
                and job.get("filename") == target.name
                and job.get("status") in {"queued", "downloading"}
            ):
                dl.cancel_job(job["job_id"])

        mgr = get_llama_server_manager()
        if mgr.status(runtime_dir).get("loaded_model") == target.name:
            mgr.stop()
        if target.suffix.lower() == ".onnx":
            try:
                from rag_agent.providers.apex_onnx import get_apex_onnx_manager

                get_apex_onnx_manager().unload(target)
            except Exception:
                pass
        try:
            target.unlink(missing_ok=True)
        except PermissionError as exc:
            raise HTTPException(
                status_code=409,
                detail=f"Model '{target.name}' is currently in use and could not be removed.",
            ) from exc
        try:
            Path(str(target) + ".part").unlink(missing_ok=True)
            Path(str(target) + ".mmproj").unlink(missing_ok=True)
            if target.suffix.lower() == ".onnx":
                Path(str(target) + ".json").unlink(missing_ok=True)
        except OSError:
            pass
        _record_audit("hf_model_delete", details={"filename": target.name})
        return {"deleted": True, "filename": target.name}

    # ---- Settings ----

    def _apply_general_mode_defaults(
        *,
        overwrite: bool = True,
        skip_keys: set[str] | None = None,
    ) -> list[str]:
        """Pre-configure all non-model settings for General Mode, leaving AI models to the user."""
        cfg = rt.load_config()
        cfg_path = cfg.config_file
        policy = get_active_policy_overrides(cfg)
        locked = policy["locked_settings"]
        rec_ctx: int | None = None
        try:
            hw = inspect_hardware()
            rec_ctx = int((hw.get("guidance") or {}).get("recommended_num_ctx") or 8192)
        except Exception:
            rec_ctx = 8192
        defaults = build_general_mode_defaults(recommended_num_ctx=rec_ctx)

        # Preserve existing embedding config if any workspace already has indexed chunks
        # under a different embedding model (avoids EmbeddingMismatchError on upgrade).
        preserve_embed = False
        if not _is_vault_locked(cfg.index_dir):
            try:
                ws_mgr = WorkspaceManager(cfg.index_dir)
                for ws_info in ws_mgr.list_workspaces():
                    if int(ws_info.get("chunk_count") or 0) > 0:
                        ws_embed = str(ws_info.get("embed_model") or "").strip()
                        if ws_embed and ws_embed != str(defaults.get("embed_model") or ""):
                            preserve_embed = True
                            break
            except Exception:
                preserve_embed = False

        skip = set(skip_keys or ())
        if preserve_embed:
            skip.update({"embed_provider", "embed_model", "embed_device"})

        existing = load_user_settings(cfg_path)
        to_write: dict[str, Any] = {}
        for key, val in defaults.items():
            if key in locked or key in skip:
                continue
            if not overwrite and key in existing:
                continue
            to_write[key] = val
        if to_write:
            update_user_settings(to_write, path=cfg_path)
        return sorted(to_write.keys())

    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        return _effective_settings_payload(rt)

    @app.post("/api/settings/general-defaults")
    def apply_general_defaults_endpoint(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        overwrite = bool(body.get("overwrite", True))
        try:
            applied_keys = _apply_general_mode_defaults(overwrite=overwrite)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if applied_keys:
            _record_audit("general_defaults_applied", details={"keys": applied_keys, "overwrite": overwrite})
        return {
            "ok": True,
            "applied_keys": applied_keys,
            **_effective_settings_payload(rt),
        }

    @app.patch("/api/settings")
    def patch_settings(updates: dict[str, Any]) -> dict[str, Any]:
        cfg = rt.load_config()
        cfg_path = cfg.config_file
        policy = get_active_policy_overrides(cfg)
        locked = policy["locked_settings"]
        allowed_models = policy["allowed_models"]
        apply_general = bool(updates.get("apply_general_defaults", False))
        filtered: dict[str, Any] = {}
        for key, val in updates.items():
            if key == "apply_general_defaults":
                continue
            if key in {"openai_api_key", "magnitude_api_key", "hf_token", "license_key"} and val == "***set***":
                continue
            filtered[key] = val

        # Prevent exfiltration of stored API keys when base URL is changed to a different host
        if (
            "openai_base_url" in filtered
            and "openai_api_key" not in filtered
            and str(filtered["openai_base_url"] or "").strip().rstrip("/")
            != str(cfg.openai_base_url or "").strip().rstrip("/")
        ):
            filtered["openai_api_key"] = ""
        if (
            "magnitude_base_url" in filtered
            and "magnitude_api_key" not in filtered
            and str(filtered["magnitude_base_url"] or "").strip().rstrip("/")
            != str(cfg.magnitude_base_url or "").strip().rstrip("/")
        ):
            filtered["magnitude_api_key"] = ""

        for key, val in filtered.items():
            if key in locked and val != locked[key]:
                raise HTTPException(
                    status_code=403,
                    detail=f"Setting '{key}' is locked by IT policy.",
                )
            if key == "llm_model" and allowed_models and str(val) not in allowed_models:
                raise HTTPException(
                    status_code=403,
                    detail=f"Model '{val}' is not permitted by IT policy allowed_models.",
                )
        try:
            update_user_settings(filtered, path=cfg_path)
            if apply_general and rt.load_config().ui_mode == "general":
                _apply_general_mode_defaults(overwrite=True, skip_keys=set(filtered.keys()))
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if "watched_folders" in filtered and enable_watcher:
            watcher.reload(rt.load_config().watched_folders)
        if any(
            k in filtered
            for k in (
                "enable_nullis_geo",
                "geo_engine_mode",
                "geo_reference_db_path",
                "apex_sidecar_url",
            )
        ):
            next_cfg = rt.load_config()
            if bool(getattr(next_cfg, "enable_nullis_geo", False)):
                rt.warm_geo_runtime(next_cfg)
        _record_audit("settings_change", details={"keys": sorted(filtered.keys())})
        return _effective_settings_payload(rt)

    @app.post("/api/settings/reset")
    def reset_settings_endpoint() -> dict[str, Any]:
        cfg = rt.load_config()
        cfg_path = cfg.config_file
        prev_license = cfg.license_key
        policy = get_active_policy_overrides(cfg)
        reset_user_settings(cfg_path)
        if prev_license:
            set_user_setting("license_key", prev_license, path=cfg_path)
        for locked_key, locked_val in policy["locked_settings"].items():
            try:
                set_user_setting(locked_key, locked_val, path=cfg_path)
            except Exception:
                pass
        if enable_watcher:
            watcher.reload(rt.load_config().watched_folders)
        return _effective_settings_payload(rt)

    # ---- Workspaces, Documents, Upload, Watch & Sync ----

    @app.get("/api/workspaces")
    def list_workspaces() -> dict[str, Any]:
        cfg = rt.load_config()
        ws_mgr = WorkspaceManager(cfg.index_dir)
        items = ws_mgr.list_workspaces()
        for item in items:
            item["active"] = item["name"] == cfg.active_workspace
            item["watched_folders"] = cfg.watched_folders.get(item["name"], [])
        return {
            "active_workspace": cfg.active_workspace,
            "workspaces": items,
        }

    @app.post("/api/workspaces")
    def create_workspace(req: WorkspaceCreateRequest) -> dict[str, Any]:
        cfg = rt.load_config()
        try:
            norm = normalize_workspace_name(req.name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        ws_mgr = WorkspaceManager(cfg.index_dir)
        ws_dir = ws_mgr.create_workspace(norm)
        return {"name": norm, "path": str(ws_dir)}

    @app.delete("/api/workspaces/{name}")
    def delete_workspace(name: str) -> dict[str, Any]:
        cfg = rt.load_config()
        try:
            norm = normalize_workspace_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        ws_mgr = WorkspaceManager(cfg.index_dir)
        lock = rt.get_workspace_lock(norm)
        with lock:
            try:
                deleted = ws_mgr.delete_workspace(norm)
            except PermissionError as exc:
                raise HTTPException(
                    status_code=409,
                    detail="Workspace files are currently in use. Please close open handles and try again.",
                ) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Workspace '{norm}' not found.")
        current = load_user_settings(cfg.config_file)
        watched = dict(current.get("watched_folders") or cfg.watched_folders or {})
        if norm in watched:
            watched.pop(norm, None)
            current["watched_folders"] = watched
            if cfg.active_workspace == norm:
                current["active_workspace"] = "default"
            save_user_settings(current, path=cfg.config_file)
            if enable_watcher:
                watcher.reload(watched)
        elif cfg.active_workspace == norm:
            set_user_setting("active_workspace", "default", path=cfg.config_file)
        return {"deleted": True, "name": norm}

    @app.post("/api/workspaces/{name}/activate")
    def activate_workspace(name: str) -> dict[str, Any]:
        cfg = rt.load_config()
        try:
            norm = normalize_workspace_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        ws_mgr = WorkspaceManager(cfg.index_dir)
        ws_mgr.create_workspace(norm)
        set_user_setting("active_workspace", norm, path=cfg.config_file)
        return {"active_workspace": norm}

    @app.get("/api/workspaces/{name}/documents")
    def list_documents(name: str) -> dict[str, Any]:
        try:
            norm = normalize_workspace_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        cfg = rt.load_config(active_workspace=norm)
        store = rt.open_store(cfg, norm)
        try:
            docs = store.list_documents()
            embed_model, embed_dim = store.get_embed_info()
            total_chunks = store.total_chunks()
        finally:
            store.close()
        return {
            "workspace": norm,
            "embed_model": embed_model,
            "embed_dim": embed_dim,
            "total_chunks": total_chunks,
            "documents": docs,
        }

    @app.post("/api/workspaces/{name}/upload")
    async def upload_documents(
        name: str,
        files: list[UploadFile] = File(...),
        ocr: bool | None = Query(default=None),
        vision: bool | None = Query(default=None),
        contextual: bool | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            norm = normalize_workspace_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        cfg = rt.load_config(active_workspace=norm)
        upload_dir = cfg.index_dir.parent / "data" / "uploads" / norm
        upload_dir.mkdir(parents=True, exist_ok=True)

        validated_files: list[tuple[UploadFile, str]] = []
        for uf in files:
            raw_name = _validate_upload_filename(uf.filename)
            if not raw_name:
                continue
            if Path(raw_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type for '{raw_name}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
                )
            validated_files.append((uf, raw_name))

        if not validated_files:
            raise HTTPException(status_code=400, detail="No valid files uploaded.")

        saved_paths: list[Path] = []
        newly_created: list[Path] = []
        current_dest: Path | None = None
        current_was_new = False
        try:
            for uf, raw_name in validated_files:
                dest = upload_dir / raw_name
                current_was_new = not dest.exists()
                current_dest = dest
                total_read = 0
                with dest.open("wb") as out_fh:
                    while True:
                        chunk = await uf.read(1024 * 1024)
                        if not chunk:
                            break
                        total_read += len(chunk)
                        if total_read > _MAX_UPLOAD_BYTES:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Uploaded file '{raw_name}' exceeds the 200 MB limit.",
                            )
                        out_fh.write(chunk)
                saved_paths.append(dest)
                if current_was_new:
                    newly_created.append(dest)
                current_dest = None
                current_was_new = False
        except HTTPException:
            if current_dest is not None and current_was_new:
                current_dest.unlink(missing_ok=True)
            for p in newly_created:
                p.unlink(missing_ok=True)
            raise
        except OSError as exc:
            if current_dest is not None and current_was_new:
                current_dest.unlink(missing_ok=True)
            for p in newly_created:
                p.unlink(missing_ok=True)
            raise HTTPException(
                status_code=500,
                detail=f"Could not save uploaded file to '{upload_dir}': {exc}",
            ) from exc
        except Exception:
            if current_dest is not None and current_was_new:
                current_dest.unlink(missing_ok=True)
            for p in newly_created:
                p.unlink(missing_ok=True)
            raise

        def _cleanup_new(targets: list[Path]) -> None:
            new_set = set(newly_created)
            for p in targets:
                if p in new_set:
                    p.unlink(missing_ok=True)

        try:
            res = await asyncio.to_thread(
                rt.sync_workspace,
                norm,
                saved_paths,
                force=False,
                prune=False,
                enable_ocr=ocr,
                enable_vision_parsing=vision,
                enable_contextual_summaries=contextual,
            )
        except EmbeddingMismatchError as exc:
            _cleanup_new(saved_paths)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except _PROVIDER_EXC as exc:
            _cleanup_new(saved_paths)
            raise HTTPException(
                status_code=503,
                detail=f"Could not index uploaded file(s): {exc}",
            ) from exc
        except Exception as exc:
            _cleanup_new(saved_paths)
            raise HTTPException(
                status_code=500,
                detail=f"Unexpected error while indexing uploaded file(s): {exc}",
            ) from exc

        failed_names = {item.get("filename", "") for item in (res.failed or [])}
        if failed_names:
            _cleanup_new([p for p in saved_paths if p.name in failed_names])
            if res.indexed == 0 and res.skipped == 0 and res.empty == 0:
                reasons = "; ".join(
                    f"{item.get('filename', 'file')}: {item.get('error', 'parse error')}"
                    for item in res.failed
                )
                raise HTTPException(
                    status_code=422,
                    detail=f"Failed to process uploaded file(s): {reasons}",
                )

        succeeded_files = [p.name for p in saved_paths if p.name not in failed_names]
        _record_audit(
            "upload",
            workspace=norm,
            details={
                "files": succeeded_files,
                "indexed": res.indexed,
                "failed": len(res.failed),
            },
        )
        return {
            "workspace": norm,
            "uploaded_files": succeeded_files,
            "failed_files": list(res.failed),
            "sync": asdict(res),
        }

    @app.delete("/api/workspaces/{name}/documents/{doc_id}")
    def delete_document(
        name: str,
        doc_id: str,
        delete_file: bool = Query(default=False),
    ) -> dict[str, Any]:
        try:
            norm = normalize_workspace_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        cfg = rt.load_config(active_workspace=norm)
        lock = rt.get_workspace_lock(norm)
        with lock:
            store = rt.open_store(cfg, norm)
            try:
                doc_path: Path | None = None
                for d in store.list_documents():
                    if d["doc_id"] == doc_id:
                        doc_path = Path(d["path"])
                        break
                deleted = store.delete_documents([doc_id])
                remaining_chunks = store.total_chunks()
            finally:
                store.close()

        if deleted == 0:
            raise HTTPException(
                status_code=404,
                detail=f"Document '{doc_id}' not found in workspace '{norm}'.",
            )
        if delete_file and doc_path and doc_path.exists():
            uploads_root = (cfg.index_dir.parent / "data" / "uploads").resolve()
            try:
                if doc_path.resolve().is_relative_to(uploads_root):
                    doc_path.unlink()
            except OSError:
                pass
        _record_audit(
            "delete_doc",
            workspace=norm,
            details={"doc_id": doc_id, "delete_file": delete_file},
        )
        return {
            "workspace": norm,
            "deleted": deleted,
            "doc_id": doc_id,
            "remaining_chunks": remaining_chunks,
        }

    @app.get("/api/workspaces/{name}/documents/{doc_id}/page-preview", include_in_schema=False)
    def pdf_page_preview(
        name: str,
        doc_id: str,
        page: int = Query(default=1, ge=1),
        q: str = Query(default=""),
    ) -> Response:
        try:
            norm = normalize_workspace_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        cfg = rt.load_config()
        store = rt.open_store(cfg, norm)
        try:
            docs = store.list_documents()
            target = next((d for d in docs if d["doc_id"] == doc_id), None)
            stored_boxes = store.get_page_boxes(doc_id, page) if target else []
        finally:
            store.close()
        if not target:
            raise HTTPException(status_code=404, detail="Document not found.")

        doc_path = Path(str(target.get("path") or ""))
        if doc_path.suffix.lower() != ".pdf" or not doc_path.exists():
            raise HTTPException(status_code=404, detail="Source PDF file not available on disk.")

        try:
            png_bytes, boxes = render_pdf_page_with_highlights(
                doc_path,
                page,
                excerpt=q,
                fallback_boxes=stored_boxes,
                enable_ocr_fallback=True,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"X-Highlight-Count": str(len(boxes))},
        )

    @app.get("/api/workspaces/{name}/documents/{doc_id}/history")
    def document_history(name: str, doc_id: str) -> dict[str, Any]:
        try:
            norm = normalize_workspace_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        cfg = rt.load_config()
        store = rt.open_store(cfg, norm)
        try:
            hist = store.get_document_history(doc_id)
        finally:
            store.close()
        if hist["current_version"] is None and not hist["archived_chunks"]:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"workspace": norm, **hist}

    @app.post("/api/workspaces/{name}/watch")
    def watch_folder(name: str, req: WatchFolderRequest) -> dict[str, Any]:
        try:
            norm = normalize_workspace_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved = Path(req.folder).resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise HTTPException(
                status_code=400, detail=f"Directory not found: {resolved}"
            )

        cfg = rt.load_config()
        current = load_user_settings(cfg.config_file)
        watched = dict(current.get("watched_folders") or cfg.watched_folders)
        ws_list = list(watched.get(norm, []))
        if str(resolved) not in ws_list:
            ws_list.append(str(resolved))
        watched[norm] = ws_list
        set_user_setting("watched_folders", watched, path=cfg.config_file)
        if enable_watcher:
            watcher.reload(watched)
        return {"workspace": norm, "watched_folders": ws_list}

    @app.delete("/api/workspaces/{name}/watch")
    def unwatch_folder(name: str, req: WatchFolderRequest) -> dict[str, Any]:
        try:
            norm = normalize_workspace_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved = str(Path(req.folder).resolve())
        cfg = rt.load_config()
        current = load_user_settings(cfg.config_file)
        watched = dict(current.get("watched_folders") or cfg.watched_folders)
        ws_list = [
            p for p in watched.get(norm, []) if p != resolved and p != req.folder
        ]
        watched[norm] = ws_list
        current["watched_folders"] = watched
        save_user_settings(current, path=cfg.config_file)
        if enable_watcher:
            watcher.reload(watched)
        return {"workspace": norm, "watched_folders": ws_list}

    @app.get("/api/watcher/status")
    def watcher_status() -> dict[str, Any]:
        return watcher.status()

    @app.post("/api/workspaces/{name}/sync")
    def sync_workspace_endpoint(name: str, req: SyncRequest) -> dict[str, Any]:
        try:
            norm = normalize_workspace_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        cfg = rt.load_config(active_workspace=norm, enable_ocr=req.ocr)
        if req.paths:
            target_paths = [Path(p) for p in req.paths]
        else:
            target_paths = [Path(p) for p in cfg.watched_folders.get(norm, [])]
        if not target_paths:
            raise HTTPException(
                status_code=400,
                detail=f"No paths provided and no watched folders configured for '{norm}'.",
            )
        try:
            res = rt.sync_workspace(
                norm,
                target_paths,
                force=req.force,
                prune=req.prune,
                enable_ocr=req.ocr,
                enable_vision_parsing=req.vision,
                enable_contextual_summaries=req.contextual,
            )
        except EmbeddingMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"workspace": norm, "sync": asdict(res)}

    @app.post("/api/workspaces/{name}/reindex")
    def reindex_workspace_endpoint(name: str) -> dict[str, Any]:
        try:
            norm = normalize_workspace_name(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            res = rt.reindex_workspace(norm)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to re-index workspace '{norm}': {exc}",
            ) from exc
        _record_audit(
            "reindex",
            workspace=norm,
            details={
                "documents": res.get("documents", 0),
                "chunks": res.get("chunks", 0),
                "embed_model": res.get("embed_model", ""),
                "embed_dim": res.get("embed_dim", 0),
            },
        )
        return {"ok": True, "workspace": norm, **res}

    # ---- Retrieval Diagnostics ----

    @app.post("/api/search")
    def search_endpoint(req: SearchRequest) -> dict[str, Any]:
        cfg = rt.load_config(
            active_workspace=_normalize_ws_or_400(req.workspace),
        )
        store = rt.open_store(cfg, cfg.active_workspace)
        try:
            if store.total_chunks() == 0:
                return {
                    "workspace": cfg.active_workspace,
                    "query": req.query,
                    "hybrid_ms": 0.0,
                    "rerank_ms": 0.0,
                    "hybrid": [],
                    "reranked": [],
                }
            agent = rt.create_agent(cfg, store)
            hybrid, reranked, hybrid_ms, rerank_ms = agent.retrieve_with_stages(
                req.query, top_k=req.top_k
            )
            return {
                "workspace": cfg.active_workspace,
                "query": req.query,
                "hybrid_ms": round(hybrid_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "hybrid": [
                    {
                        "doc_id": c["doc_id"],
                        "filename": c["filename"],
                        "page": int(c["page"]),
                        "section": c["section"],
                        "chunk_index": int(c["chunk_index"]),
                        "dense_rank": c.get("dense_rank"),
                        "bm25_rank": c.get("bm25_rank"),
                        "rrf_score": round(float(c.get("rrf_score", 0.0)), 4),
                        "text": c["text"],
                    }
                    for c in hybrid[: req.top_k]
                ],
                "reranked": serialize_sources(reranked),
            }
        except EmbeddingMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            store.close()

    # ---- Persistent User Memory ----

    @app.get("/api/memory")
    def list_memories_endpoint() -> dict[str, Any]:
        cfg = rt.load_config()
        mem_store = rt.open_memory_store(cfg)
        try:
            return {"memories": mem_store.list_memories()}
        finally:
            mem_store.close()

    @app.post("/api/memory")
    def create_memory_endpoint(req: MemoryCreateRequest) -> dict[str, Any]:
        cfg = rt.load_config()
        mem_store = rt.open_memory_store(cfg)
        try:
            item = mem_store.add_memory(
                req.content,
                category=req.category,
                key=req.key,
                enabled=req.enabled,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            mem_store.close()
        _record_audit(
            "memory_add",
            workspace=cfg.active_workspace,
            details={"category": item["category"], "key": item["key"]},
        )
        return item

    @app.patch("/api/memory/{memory_id}")
    def update_memory_endpoint(
        memory_id: str, req: MemoryUpdateRequest
    ) -> dict[str, Any]:
        cfg = rt.load_config()
        mem_store = rt.open_memory_store(cfg)
        try:
            item = mem_store.update_memory(
                memory_id,
                content=req.content,
                category=req.category,
                key=req.key,
                enabled=req.enabled,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            mem_store.close()
        if item is None:
            raise HTTPException(
                status_code=404, detail=f"Memory '{memory_id}' not found."
            )
        return item

    @app.delete("/api/memory/{memory_id}")
    def delete_memory_endpoint(memory_id: str) -> dict[str, Any]:
        cfg = rt.load_config()
        mem_store = rt.open_memory_store(cfg)
        try:
            deleted = mem_store.delete_memory(memory_id)
        finally:
            mem_store.close()
        if not deleted:
            raise HTTPException(
                status_code=404, detail=f"Memory '{memory_id}' not found."
            )
        return {"deleted": True, "memory_id": memory_id}

    # ---- Direct Chat File & Image Attachment Parser ----

    @app.post("/api/chat/attachments/parse")
    async def parse_chat_attachments_endpoint(
        files: list[UploadFile] = File(...),
    ) -> dict[str, Any]:
        """Parse dropped/pasted images or documents into ephemeral per-turn chat context."""
        if len(files) > _MAX_CHAT_ATT_FILES:
            raise HTTPException(
                status_code=400,
                detail=f"Attach at most {_MAX_CHAT_ATT_FILES} files per message.",
            )

        staged: list[tuple[str, str, bytes]] = []
        allowed_all = CHAT_ATTACHMENT_IMG_EXTS | CHAT_ATTACHMENT_DOC_EXTS
        for uf in files:
            raw_name = _validate_upload_filename(uf.filename, fallback="pasted_image.png")
            suffix = Path(raw_name).suffix.lower()
            if not suffix and (uf.content_type or "").startswith("image/"):
                suffix = ".png"
                raw_name = f"{raw_name}.png"
            if suffix not in allowed_all:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported chat attachment type '{suffix or raw_name}'.",
                )
            chunks: list[bytes] = []
            total_att_bytes = 0
            while True:
                chunk = await uf.read(1024 * 1024)
                if not chunk:
                    break
                total_att_bytes += len(chunk)
                if total_att_bytes > _MAX_CHAT_ATT_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Attachment '{raw_name}' exceeds the 20 MB direct-chat limit.",
                    )
                chunks.append(chunk)
            data = b"".join(chunks)
            if not data:
                raise HTTPException(status_code=400, detail=f"Attachment '{raw_name}' is empty.")
            staged.append((raw_name, suffix, data))

        def _extract_sync() -> list[dict[str, Any]]:
            out_items: list[dict[str, Any]] = []
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                tmp_dir = Path(tmp)
                for fname, suffix, raw_bytes in staged:
                    att_id = f"att_{uuid.uuid4().hex[:10]}"
                    if suffix in CHAT_ATTACHMENT_IMG_EXTS:
                        from PIL import Image

                        try:
                            with Image.open(io.BytesIO(raw_bytes)) as img_obj:
                                norm_img = img_obj.convert("RGB")
                                buf = io.BytesIO()
                                norm_img.save(buf, format="PNG")
                                png_bytes = buf.getvalue()
                        except Exception as exc:
                            raise HTTPException(
                                status_code=400,
                                detail=f"Could not decode image '{fname}': {exc}",
                            ) from exc

                        ocr_text = ""
                        try:
                            ocr_engine = get_rapidocr_engine()
                            if ocr_engine is not None:
                                res, _ = ocr_engine(png_bytes)
                                if res:
                                    ocr_text = "\n".join(
                                        str(line[1]).strip() for line in res if len(line) >= 2 and str(line[1]).strip()
                                    )
                        except Exception:
                            ocr_text = ""

                        b64 = base64.b64encode(png_bytes).decode("ascii")
                        out_items.append(
                            {
                                "id": att_id,
                                "filename": fname,
                                "kind": "image",
                                "mime_type": "image/png",
                                "size_bytes": len(png_bytes),
                                "page_count": 1,
                                "char_count": len(ocr_text),
                                "ocr_text": ocr_text[:_MAX_CHAT_ATT_CHARS],
                                "text": "",
                                "image_b64": b64,
                                "preview": (ocr_text[:200] if ocr_text else "Image attached"),
                            }
                        )
                    else:
                        att_dir = tmp_dir / att_id
                        att_dir.mkdir(parents=True, exist_ok=True)
                        tmp_path = att_dir / fname
                        tmp_path.write_bytes(raw_bytes)
                        page_count = 1
                        if suffix in SUPPORTED_EXTENSIONS:
                            try:
                                pages = extract_pages(tmp_path, enable_ocr=True, ocr_engine="rapidocr")
                            except Exception as exc:
                                raise HTTPException(
                                    status_code=400,
                                    detail=f"Could not read document '{fname}': {exc}",
                                ) from exc
                            page_count = max(1, len(pages))
                            combined = "\n\n".join(f"[{fname}, p.{p}]\n{txt}" for p, txt in pages if txt.strip())
                        else:
                            combined = raw_bytes.decode("utf-8", errors="replace").strip()
                        clipped = combined[:_MAX_CHAT_ATT_CHARS]
                        out_items.append(
                            {
                                "id": att_id,
                                "filename": fname,
                                "kind": "document",
                                "mime_type": "text/plain",
                                "size_bytes": len(raw_bytes),
                                "page_count": page_count,
                                "char_count": len(combined),
                                "ocr_text": "",
                                "text": clipped,
                                "image_b64": "",
                                "preview": clipped[:200],
                            }
                        )
            return out_items

        parsed = await asyncio.to_thread(_extract_sync)
        return {"attachments": parsed}

    # ---- Chat (Sync & SSE Streaming) ----

    @app.post("/api/chat")
    def chat_endpoint(req: ChatRequest) -> dict[str, Any]:
        cfg = rt.load_config(
            active_workspace=_normalize_ws_or_400(req.workspace),
            provider=req.provider,
            llm_model=req.model,
            rag_mode=req.rag_mode,
            think=req.think,
        )
        a_mode = (req.assistant_mode or "rag").strip().lower()
        if a_mode not in {"rag", "general", "analyst"}:
            a_mode = "rag"

        policy = get_active_policy_overrides(cfg)
        web_locked = "enable_web_search" in set(policy.get("locked_settings", {}).keys())
        if req.web_search is not None and not web_locked:
            cfg.enable_web_search = bool(req.web_search)
        force_ws = bool(req.web_search is True and cfg.enable_web_search)
        allowed_models = policy["allowed_models"]
        requested_model = (req.model or "").strip()
        if allowed_models and (
            (requested_model and requested_model not in allowed_models)
            or cfg.llm_model not in allowed_models
        ):
            bad_model = requested_model or cfg.llm_model
            raise HTTPException(
                status_code=403,
                detail=f"Model '{bad_model}' is not permitted by IT policy allowed_models.",
            )

        llm_provider = rt.create_provider(cfg)
        try:
            vision_ok = False
            if any(str(a.get("kind") or "").lower() == "image" for a in (req.attachments or []) if isinstance(a, dict)):
                try:
                    vision_ok = bool(llm_provider.get_capabilities(cfg.llm_model).vision)
                except Exception:
                    vision_ok = False
            att_ctx, att_images, att_names = _format_chat_attachments(
                req.attachments, vision_supported=vision_ok
            )
            effective_q = (req.question or "").strip() or (
                "Please analyze the attached file(s)." if (att_ctx or att_images) else ""
            )
            if not effective_q:
                raise HTTPException(status_code=400, detail="Question or attachment is required.")
            stored_q = effective_q if not att_names else f"{effective_q}\n\n[Attached: {', '.join(att_names)}]"

            if _is_vault_locked(cfg.index_dir):
                if a_mode != "general":
                    return {
                        "thread_id": req.thread_id or "",
                        "msg_id": "",
                        "answer": _VAULT_LOCKED_DOC_REPLY,
                        "thinking": "",
                        "mode": "vault_locked",
                        "provider": cfg.provider,
                        "model": cfg.llm_model,
                        "workspace": cfg.active_workspace,
                        "tool_calls": [],
                        "top_rerank_score": 0.0,
                        "latency_s": 0.0,
                        "sources": [],
                        "citation_verification": None,
                        "trust_calibration": None,
                    }
                t0 = time.perf_counter()
                safe_msgs, hook_meta = run_before_llm_request(
                    _build_locked_general_messages(
                        effective_q,
                        req.history,
                        attachment_context=att_ctx,
                        images=att_images,
                    ),
                    {
                        "license_key": cfg.license_key,
                        "config_file": str(cfg.config_file),
                        "provider": cfg.provider,
                        "model": cfg.llm_model,
                        "workspace": cfg.active_workspace,
                    },
                )
                try:
                    resp = llm_provider.chat(
                        cfg.llm_model,
                        safe_msgs,
                        temperature=cfg.temperature,
                        num_ctx=cfg.num_ctx,
                        think=cfg.think,
                    )
                except _PROVIDER_EXC as exc:
                    low_msg = str(exc).lower()
                    code = 503 if ("connect" in low_msg or "unavailable" in low_msg) else 502
                    raise HTTPException(status_code=code, detail=str(exc) or "Provider error.") from exc
                restored_content = _restore_hook_text(resp.content, hook_meta)
                ans_clean = (
                    restored_content
                    if ("emoji" in effective_q.lower())
                    else strip_decorative_emojis(restored_content)
                )
                return {
                    "thread_id": req.thread_id or "",
                    "msg_id": "",
                    "answer": ans_clean,
                    "thinking": resp.thinking,
                    "mode": "general_ephemeral",
                    "provider": llm_provider.name,
                    "model": cfg.llm_model,
                    "workspace": cfg.active_workspace,
                    "tool_calls": [],
                    "top_rerank_score": 0.0,
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "sources": [],
                    "citation_verification": None,
                    "trust_calibration": None,
                    "progress_steps": [],
                    "auto_scoped": False,
                    "auto_attributed_count": 0,
                    "web_sources": [],
                }
        finally:
            close_fn = getattr(llm_provider, "close", None)
            if callable(close_fn):
                close_fn()

        store = None
        chat_store = None
        mem_store = None
        try:
            store = rt.open_store(cfg, cfg.active_workspace)
            chat_store = rt.open_chat_store(cfg)
            mem_store = rt.open_memory_store(cfg)
            has_direct_atts = bool(att_ctx or att_images)
            if a_mode == "rag" and store.total_chunks() == 0 and not has_direct_atts:
                raise HTTPException(
                    status_code=400,
                    detail=f"Workspace '{cfg.active_workspace}' has no indexed chunks.",
                )
            thread_id = req.thread_id
            existing_thread = chat_store.get_thread(thread_id) if thread_id else None
            effective_history = list(req.history or [])
            if not effective_history and existing_thread:
                effective_history = [
                    {"role": str(m.get("role") or ""), "content": str(m.get("content") or "")}
                    for m in (existing_thread.get("messages") or [])[-24:]
                    if m.get("role") in {"user", "assistant"} and str(m.get("content") or "").strip()
                ]
            if not thread_id or not existing_thread:
                thread_id = chat_store.create_thread(
                    workspace=cfg.active_workspace, model=cfg.llm_model
                )["thread_id"]
            chat_store.add_message(thread_id, "user", stored_q)

            agent = rt.create_agent(cfg, store, memory_store=mem_store)
            res = agent.ask(
                effective_q,
                history=effective_history,
                assistant_mode=a_mode,
                attachment_context=att_ctx,
                images=att_images,
                doc_ids=req.doc_ids,
                force_web_search=force_ws,
            )
            sources = serialize_sources(res.retrieved_chunks)
            cite_check = (
                verify_citations(res.answer, sources, reranker=rt.get_reranker(cfg))
                if sources
                else None
            )
            trust_cal = (
                calibrate_trust_score(
                    sources,
                    cite_check,
                    logprobs=getattr(res, "logprobs", None),
                    min_rerank_score=cfg.min_rerank_score,
                )
                if sources
                else None
            )
            saved_msg = chat_store.add_message(
                thread_id,
                "assistant",
                res.answer,
                thinking=res.thinking,
                mode=res.mode,
                provider=res.provider,
                model=cfg.llm_model,
                tool_calls=res.tool_calls,
                sources=sources,
                web_sources=list(getattr(res, "web_sources", None) or []),
                top_rerank_score=res.top_rerank_score,
                latency_s=res.latency_s,
            )
            _record_audit(
                "chat",
                workspace=cfg.active_workspace,
                details={
                    "thread_id": thread_id,
                    "model": cfg.llm_model,
                    "mode": res.mode,
                    "assistant_mode": a_mode,
                    "source_count": len(sources),
                },
            )
            return {
                "thread_id": thread_id,
                "msg_id": saved_msg["msg_id"],
                "answer": res.answer,
                "thinking": res.thinking,
                "mode": res.mode,
                "provider": res.provider,
                "model": cfg.llm_model,
                "workspace": cfg.active_workspace,
                "tool_calls": res.tool_calls,
                "top_rerank_score": round(res.top_rerank_score, 4),
                "latency_s": round(res.latency_s, 3),
                "sources": sources,
                "citation_verification": cite_check,
                "trust_calibration": trust_cal,
                "progress_steps": list(getattr(res, "progress_steps", None) or []),
                "auto_scoped": bool(getattr(res, "auto_scoped", False)),
                "auto_attributed_count": int(getattr(res, "auto_attributed_count", 0)),
                "web_sources": list(getattr(res, "web_sources", None) or []),
                "geo_reference_hits": list(getattr(res, "geo_reference_hits", None) or []),
                "geo_reference_latency_ms": round(float(getattr(res, "geo_reference_latency_ms", 0.0) or 0.0), 3),
                "geo_qa_warnings": list(getattr(res, "geo_qa_warnings", None) or []),
                "geo_tier_used": str(getattr(res, "geo_tier_used", "") or ""),
            }
        except EmbeddingMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except _PROVIDER_EXC as exc:
            low_msg = str(exc).lower()
            code = 503 if ("connect" in low_msg or "unavailable" in low_msg) else 502
            raise HTTPException(status_code=code, detail=str(exc) or "Provider error.") from exc
        finally:
            agent_close = getattr(getattr(locals().get("agent"), "provider", None), "close", None)
            if callable(agent_close):
                agent_close()
            if mem_store is not None:
                mem_store.close()
            if chat_store is not None:
                chat_store.close()
            if store is not None:
                store.close()

    @app.post("/api/chat/stream")
    def chat_stream_endpoint(req: ChatRequest) -> StreamingResponse:
        cfg = rt.load_config(
            active_workspace=_normalize_ws_or_400(req.workspace),
            provider=req.provider,
            llm_model=req.model,
            rag_mode=req.rag_mode,
            think=req.think,
        )
        a_mode = (req.assistant_mode or "rag").strip().lower()
        if a_mode not in {"rag", "general", "analyst"}:
            a_mode = "rag"

        policy = get_active_policy_overrides(cfg)
        web_locked = "enable_web_search" in set(policy.get("locked_settings", {}).keys())
        if req.web_search is not None and not web_locked:
            cfg.enable_web_search = bool(req.web_search)
        force_ws = bool(req.web_search is True and cfg.enable_web_search)
        allowed_models = policy["allowed_models"]
        requested_model = (req.model or "").strip()
        if allowed_models and (
            (requested_model and requested_model not in allowed_models)
            or cfg.llm_model not in allowed_models
        ):
            bad_model = requested_model or cfg.llm_model
            raise HTTPException(
                status_code=403,
                detail=f"Model '{bad_model}' is not permitted by IT policy allowed_models.",
            )

        def event_generator():
            llm_provider = rt.create_provider(cfg)
            try:
                vision_ok = False
                if any(str(a.get("kind") or "").lower() == "image" for a in (req.attachments or []) if isinstance(a, dict)):
                    try:
                        vision_ok = bool(llm_provider.get_capabilities(cfg.llm_model).vision)
                    except Exception:
                        vision_ok = False
                att_ctx, att_images, att_names = _format_chat_attachments(
                    req.attachments, vision_supported=vision_ok
                )
                effective_q = (req.question or "").strip() or (
                    "Please analyze the attached file(s)." if (att_ctx or att_images) else ""
                )
                if not effective_q:
                    yield _sse_frame("error", {"detail": "Question or attachment is required."})
                    return
                stored_q = effective_q if not att_names else f"{effective_q}\n\n[Attached: {', '.join(att_names)}]"

                if _is_vault_locked(cfg.index_dir):
                    if a_mode != "general":
                        yield _sse_frame("token", {"text": _VAULT_LOCKED_DOC_REPLY})
                        yield _sse_frame(
                            "done",
                            {
                                "thread_id": req.thread_id or "",
                                "msg_id": "",
                                "answer": _VAULT_LOCKED_DOC_REPLY,
                                "thinking": "",
                                "mode": "vault_locked",
                                "provider": cfg.provider,
                                "model": cfg.llm_model,
                                "workspace": cfg.active_workspace,
                                "tool_calls": [],
                                "top_rerank_score": 0.0,
                                "latency_s": 0.0,
                                "citation_verification": None,
                                "trust_calibration": None,
                            },
                        )
                        return
                    try:
                        t0 = time.perf_counter()
                        safe_msgs, hook_meta = run_before_llm_request(
                            _build_locked_general_messages(
                                effective_q,
                                req.history,
                                attachment_context=att_ctx,
                                images=att_images,
                            ),
                            {
                                "license_key": cfg.license_key,
                                "config_file": str(cfg.config_file),
                                "provider": cfg.provider,
                                "model": cfg.llm_model,
                                "workspace": cfg.active_workspace,
                            },
                        )
                        thinking_parts: list[str] = []
                        answer_parts: list[str] = []
                        for chunk in llm_provider.stream_chat(
                            cfg.llm_model,
                            safe_msgs,
                            temperature=cfg.temperature,
                            num_ctx=cfg.num_ctx,
                            think=cfg.think,
                        ):
                            if chunk.kind == "thinking" and chunk.text:
                                thinking_parts.append(chunk.text)
                                yield _sse_frame("thinking", {"text": chunk.text})
                            elif chunk.kind == "token" and chunk.text:
                                answer_parts.append(chunk.text)
                                yield _sse_frame("token", {"text": chunk.text})
                        ans_clean = _restore_hook_text("".join(answer_parts), hook_meta)
                        if "emoji" not in effective_q.lower():
                            ans_clean = strip_decorative_emojis(ans_clean)
                        yield _sse_frame(
                            "done",
                            {
                                "thread_id": req.thread_id or "",
                                "msg_id": "",
                                "answer": ans_clean,
                                "thinking": "".join(thinking_parts),
                                "mode": "general_ephemeral",
                                "provider": llm_provider.name,
                                "model": cfg.llm_model,
                                "workspace": cfg.active_workspace,
                                "tool_calls": [],
                                "top_rerank_score": 0.0,
                                "latency_s": round(time.perf_counter() - t0, 3),
                                "citation_verification": None,
                                "trust_calibration": None,
                                "progress_steps": [],
                                "auto_scoped": False,
                                "auto_attributed_count": 0,
                                "web_sources": [],
                            },
                        )
                    except Exception as exc:
                        yield _sse_frame("error", {"detail": str(exc) or type(exc).__name__})
                    return

                store = None
                chat_store = None
                mem_store = None
                try:
                    store = rt.open_store(cfg, cfg.active_workspace)
                    chat_store = rt.open_chat_store(cfg)
                    mem_store = rt.open_memory_store(cfg)
                    has_direct_atts = bool(att_ctx or att_images)
                    if a_mode == "rag" and store.total_chunks() == 0 and not has_direct_atts:
                        yield _sse_frame(
                            "error",
                            {
                                "detail": f"Workspace '{cfg.active_workspace}' has no indexed chunks."
                            },
                        )
                        return

                    thread_id = req.thread_id
                    existing_thread = chat_store.get_thread(thread_id) if thread_id else None
                    effective_history = list(req.history or [])
                    if not effective_history and existing_thread:
                        effective_history = [
                            {"role": str(m.get("role") or ""), "content": str(m.get("content") or "")}
                            for m in (existing_thread.get("messages") or [])[-24:]
                            if m.get("role") in {"user", "assistant"} and str(m.get("content") or "").strip()
                        ]
                    if not thread_id or not existing_thread:
                        thread_id = chat_store.create_thread(
                            workspace=cfg.active_workspace, model=cfg.llm_model
                        )["thread_id"]
                    chat_store.add_message(thread_id, "user", stored_q)

                    agent = rt.create_agent(cfg, store, memory_store=mem_store)
                    thread_event_sent = False
                    for ev in agent.ask_stream(
                        effective_q,
                        history=effective_history,
                        assistant_mode=a_mode,
                        attachment_context=att_ctx,
                        images=att_images,
                        doc_ids=req.doc_ids,
                        force_web_search=force_ws,
                    ):
                        ev_type = ev["type"]
                        if ev_type == "done":
                            if not thread_event_sent:
                                thread_event_sent = True
                                yield _sse_frame("thread", {"thread_id": thread_id})
                            res = ev["result"]
                            sources = serialize_sources(res.retrieved_chunks)
                            cite_check = (
                                verify_citations(
                                    res.answer, sources, reranker=rt.get_reranker(cfg)
                                )
                                if sources
                                else None
                            )
                            trust_cal = (
                                calibrate_trust_score(
                                    sources,
                                    cite_check,
                                    logprobs=getattr(res, "logprobs", None),
                                    min_rerank_score=cfg.min_rerank_score,
                                )
                                if sources
                                else None
                            )
                            saved_msg = chat_store.add_message(
                                thread_id,
                                "assistant",
                                res.answer,
                                thinking=res.thinking,
                                mode=res.mode,
                                provider=res.provider,
                                model=cfg.llm_model,
                                tool_calls=res.tool_calls,
                                sources=sources,
                                web_sources=list(getattr(res, "web_sources", None) or []),
                                top_rerank_score=res.top_rerank_score,
                                latency_s=res.latency_s,
                            )
                            payload = {
                                "thread_id": thread_id,
                                "msg_id": saved_msg["msg_id"],
                                "answer": res.answer,
                                "thinking": res.thinking,
                                "mode": res.mode,
                                "provider": res.provider,
                                "model": cfg.llm_model,
                                "workspace": cfg.active_workspace,
                                "tool_calls": res.tool_calls,
                                "top_rerank_score": round(res.top_rerank_score, 4),
                                "latency_s": round(res.latency_s, 3),
                                "citation_verification": cite_check,
                                "trust_calibration": trust_cal,
                                "progress_steps": list(getattr(res, "progress_steps", None) or []),
                                "auto_scoped": bool(getattr(res, "auto_scoped", False)),
                                "auto_attributed_count": int(getattr(res, "auto_attributed_count", 0)),
                                "web_sources": list(getattr(res, "web_sources", None) or []),
                                "geo_reference_hits": list(getattr(res, "geo_reference_hits", None) or []),
                                "geo_reference_latency_ms": round(
                                    float(getattr(res, "geo_reference_latency_ms", 0.0) or 0.0), 3
                                ),
                                "geo_qa_warnings": list(getattr(res, "geo_qa_warnings", None) or []),
                                "geo_tier_used": str(getattr(res, "geo_tier_used", "") or ""),
                            }
                            yield _sse_frame("done", payload)
                            _record_audit(
                                "chat",
                                workspace=cfg.active_workspace,
                                details={
                                    "thread_id": thread_id,
                                    "model": cfg.llm_model,
                                    "mode": res.mode,
                                    "assistant_mode": a_mode,
                                    "source_count": len(sources),
                                },
                            )
                        else:
                            yield _sse_frame(
                                ev_type, {k: v for k, v in ev.items() if k != "type"}
                            )
                            if not thread_event_sent:
                                thread_event_sent = True
                                yield _sse_frame("thread", {"thread_id": thread_id})
                except EmbeddingMismatchError as exc:
                    if not locals().get("thread_event_sent", True) and locals().get("thread_id"):
                        thread_event_sent = True
                        yield _sse_frame("thread", {"thread_id": thread_id})
                    yield _sse_frame("error", {"detail": str(exc)})
                except Exception as exc:
                    if not locals().get("thread_event_sent", True) and locals().get("thread_id"):
                        thread_event_sent = True
                        yield _sse_frame("thread", {"thread_id": thread_id})
                    yield _sse_frame("error", {"detail": str(exc) or type(exc).__name__})
                finally:
                    agent_close = getattr(getattr(locals().get("agent"), "provider", None), "close", None)
                    if callable(agent_close):
                        agent_close()
                    if mem_store is not None:
                        mem_store.close()
                    if chat_store is not None:
                        chat_store.close()
                    if store is not None:
                        store.close()
            finally:
                close_fn = getattr(llm_provider, "close", None)
                if callable(close_fn):
                    close_fn()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    class _LockedNullStore:
        """Read-only empty store placeholder when Encrypted Vault is locked."""

        def total_chunks(self) -> int:
            return 0

        def list_documents(self) -> list[dict[str, Any]]:
            return []

        def close(self) -> None:
            return None

    @app.post("/api/research/plan")
    def research_plan_endpoint(req: ResearchPlanRequest) -> dict[str, Any]:
        cfg = rt.load_config(
            active_workspace=_normalize_ws_or_400(req.workspace),
            provider=req.provider,
            llm_model=req.model,
        )
        policy = get_active_policy_overrides(cfg)
        web_locked = "enable_web_search" in set(policy.get("locked_settings", {}).keys())
        if req.web_search is not None and not web_locked:
            cfg.enable_web_search = bool(req.web_search)
        allowed_models = policy["allowed_models"]
        requested_model = (req.model or "").strip()
        if allowed_models and (
            (requested_model and requested_model not in allowed_models)
            or cfg.llm_model not in allowed_models
        ):
            bad_model = requested_model or cfg.llm_model
            raise HTTPException(
                status_code=403,
                detail=f"Model '{bad_model}' is not permitted by IT policy allowed_models.",
            )

        att_names = [
            str(a.get("filename") or "attachment").strip()
            for a in (req.attachments or [])
            if isinstance(a, dict)
        ]
        effective_q = (req.question or "").strip() or (
            "Research and analyze the attached files." if att_names else ""
        )
        if not effective_q:
            raise HTTPException(status_code=400, detail="Research topic or attachment is required.")

        vault_locked = _is_vault_locked(cfg.index_dir)
        doc_names: list[str] = []
        has_tables = False
        effective_history = list(req.history or [])

        store = _LockedNullStore() if vault_locked else rt.open_store(cfg, cfg.active_workspace)
        chat_store = rt.open_chat_store(cfg) if not vault_locked else None
        try:
            if not effective_history and chat_store is not None and req.thread_id:
                existing = chat_store.get_thread(req.thread_id)
                if existing:
                    effective_history = [
                        {"role": str(m.get("role") or ""), "content": str(m.get("content") or "")}
                        for m in (existing.get("messages") or [])[-24:]
                        if m.get("role") in {"user", "assistant"} and str(m.get("content") or "").strip()
                    ]
            if not vault_locked:
                empty_scope = req.doc_ids is not None and not any(str(d).strip() for d in req.doc_ids)
                if not empty_scope:
                    allowed_ids = (
                        {str(d).strip() for d in req.doc_ids if str(d).strip()}
                        if req.doc_ids is not None
                        else None
                    )
                    allowed_paths: set[str] = set()
                    for doc in store.list_documents():
                        if allowed_ids is None or doc.get("doc_id") in allowed_ids:
                            fname = str(doc.get("filename") or "").strip()
                            if fname:
                                doc_names.append(fname)
                            fpath = str(doc.get("path") or doc.get("filepath") or "")
                            if fpath:
                                allowed_paths.add(fpath)
                    all_tbls = list_workspace_tables(store)
                    has_tables = bool(
                        [t for t in all_tbls if str(t.get("filepath") or "") in allowed_paths]
                        if allowed_ids is not None
                        else all_tbls
                    )

            agent = rt.create_agent(cfg, store)
            plan = generate_research_plan(
                agent,
                effective_q,
                history=effective_history,
                depth=req.depth,
                uses_web=bool(cfg.enable_web_search),
                doc_names=doc_names,
                attached_names=att_names,
                has_tables=has_tables,
            )
            return {
                "ok": True,
                "plan": plan.to_dict(),
                "web_locked": bool(web_locked),
                "vault_locked": bool(vault_locked),
            }
        except _PROVIDER_EXC as exc:
            low_msg = str(exc).lower()
            code = 503 if ("connect" in low_msg or "unavailable" in low_msg) else 502
            raise HTTPException(status_code=code, detail=str(exc) or "Provider error.") from exc
        finally:
            if chat_store is not None:
                chat_store.close()
            store.close()
            close_fn = getattr(agent.provider, "close", None) if "agent" in locals() else None
            if callable(close_fn):
                close_fn()

    def _compact_research_meta(
        topic: str,
        plan_obj: dict[str, Any],
        raw_findings: list[dict[str, Any]],
        raw_followups: list[dict[str, Any]],
    ) -> dict[str, Any]:
        compact_findings: list[dict[str, Any]] = []
        for f in raw_findings or []:
            if not isinstance(f, dict):
                continue
            w_list: list[dict[str, Any]] = []
            for w in (f.get("web_hits") or [])[:6]:
                if not isinstance(w, dict):
                    continue
                item: dict[str, Any] = {
                    "title": str(w.get("title") or "")[:240],
                    "url": str(w.get("url") or ""),
                    "domain": str(w.get("domain") or "")[:120],
                    "snippet": str(w.get("snippet") or "")[:400],
                    "excerpt": str(w.get("excerpt") or "")[:1600],
                }
                if w.get("published_at"):
                    item["published_at"] = str(w["published_at"])[:20]
                if w.get("rerank_score") is not None:
                    try:
                        item["rerank_score"] = round(float(w["rerank_score"]), 4)
                    except (TypeError, ValueError):
                        pass
                w_list.append(item)

            d_list: list[dict[str, Any]] = []
            for d in (f.get("doc_hits") or [])[:6]:
                if not isinstance(d, dict):
                    continue
                d_item = {
                    "doc_id": str(d.get("doc_id") or ""),
                    "filename": str(d.get("filename") or ""),
                    "page": d.get("page", 1),
                    "section": str(d.get("section") or "")[:200],
                    "chunk_index": d.get("chunk_index", 0),
                    "text": str(d.get("text") or d.get("preview") or "")[:1200],
                    "contextual_text": str(d.get("contextual_text") or "")[:1200],
                }
                if d.get("rerank_score") is not None:
                    try:
                        d_item["rerank_score"] = round(float(d["rerank_score"]), 4)
                    except (TypeError, ValueError):
                        pass
                d_list.append(d_item)

            compact_findings.append(
                {
                    "sub_id": str(f.get("sub_id") or ""),
                    "question": str(f.get("question") or ""),
                    "source_type": str(f.get("source_type") or "web"),
                    "summary_text": str(f.get("summary_text") or "")[:2600],
                    "web_hits": w_list,
                    "doc_hits": d_list,
                    "count": int(f.get("count") or (len(w_list) + len(d_list))),
                }
            )
        return {
            "topic": str(topic or "")[:500],
            "plan": plan_obj if isinstance(plan_obj, dict) else {},
            "findings": compact_findings,
            "followups": [dict(x) for x in (raw_followups or [])[:4] if isinstance(x, dict)],
        }

    @app.post("/api/research/{run_id}/cancel")
    def research_cancel_endpoint(run_id: str) -> dict[str, Any]:
        cancelled = cancel_research_run(run_id)
        return {"ok": True, "run_id": run_id, "cancelled": bool(cancelled)}

    @app.post("/api/research/stream")
    def research_stream_endpoint(req: ResearchStreamRequest) -> StreamingResponse:
        cfg = rt.load_config(
            active_workspace=_normalize_ws_or_400(req.workspace),
            provider=req.provider,
            llm_model=req.model,
            think=req.think,
        )
        policy = get_active_policy_overrides(cfg)
        web_locked = "enable_web_search" in set(policy.get("locked_settings", {}).keys())
        if req.web_search is not None and not web_locked:
            cfg.enable_web_search = bool(req.web_search)
        allowed_models = policy["allowed_models"]
        requested_model = (req.model or "").strip()
        if allowed_models and (
            (requested_model and requested_model not in allowed_models)
            or cfg.llm_model not in allowed_models
        ):
            bad_model = requested_model or cfg.llm_model
            raise HTTPException(
                status_code=403,
                detail=f"Model '{bad_model}' is not permitted by IT policy allowed_models.",
            )

        run_id = (req.run_id or "").strip() or uuid.uuid4().hex[:12]

        def event_generator() -> Any:
            llm_provider = None
            agent = None
            cancel_event = register_research_run(run_id)
            try:
                llm_provider = rt.create_provider(cfg)
                vision_ok = False
                if any(
                    str(a.get("kind") or "").lower() == "image"
                    for a in (req.attachments or [])
                    if isinstance(a, dict)
                ):
                    try:
                        vision_ok = bool(llm_provider.get_capabilities(cfg.llm_model).vision)
                    except Exception:
                        vision_ok = False
                att_ctx, att_images, att_names = _format_chat_attachments(
                    req.attachments, vision_supported=vision_ok
                )
                effective_q = (req.question or "").strip() or (
                    "Please analyze the attached file(s)." if (att_ctx or att_images) else ""
                )
                if not effective_q:
                    yield _sse_frame("error", {"detail": "Research topic or attachment is required."})
                    return
                stored_q = (
                    effective_q
                    if not att_names
                    else f"{effective_q}\n\n[Attached: {', '.join(att_names)}]"
                )

                plan_raw = dict(req.plan or {})
                plan_raw.setdefault("depth", req.depth)
                if web_locked or not cfg.enable_web_search:
                    plan_raw["uses_web"] = False
                if att_names and not plan_raw.get("attached_names"):
                    plan_raw["attached_names"] = att_names
                plan = ResearchPlan.from_dict(plan_raw, fallback_topic=effective_q)

                vault_locked = _is_vault_locked(cfg.index_dir)
                if vault_locked:
                    if not cfg.enable_web_search:
                        yield _sse_frame("token", {"text": _VAULT_LOCKED_DOC_REPLY})
                        yield _sse_frame(
                            "done",
                            {
                                "thread_id": req.thread_id or "",
                                "msg_id": "",
                                "run_id": run_id,
                                "answer": _VAULT_LOCKED_DOC_REPLY,
                                "thinking": "",
                                "mode": "vault_locked",
                                "provider": cfg.provider,
                                "model": cfg.llm_model,
                                "workspace": cfg.active_workspace,
                                "tool_calls": [],
                                "top_rerank_score": 0.0,
                                "latency_s": 0.0,
                                "citation_verification": None,
                                "trust_calibration": None,
                                "progress_steps": [],
                                "web_sources": [],
                            },
                        )
                        return
                    plan.uses_local_docs = False
                    for sq in plan.sub_questions:
                        if sq.source_type in {"local", "data"}:
                            sq.source_type = "web"

                store = None
                chat_store = None
                mem_store = None
                try:
                    store = _LockedNullStore() if vault_locked else rt.open_store(cfg, cfg.active_workspace)
                    chat_store = None if vault_locked else rt.open_chat_store(cfg)
                    mem_store = None if vault_locked else rt.open_memory_store(cfg)
                    thread_id = req.thread_id or ""
                    existing_thread = chat_store.get_thread(thread_id) if (chat_store is not None and thread_id) else None
                    effective_history = list(req.history or [])
                    if not effective_history and existing_thread:
                        effective_history = [
                            {"role": str(m.get("role") or ""), "content": str(m.get("content") or "")}
                            for m in (existing_thread.get("messages") or [])[-24:]
                            if m.get("role") in {"user", "assistant"} and str(m.get("content") or "").strip()
                        ]
                    if chat_store is not None:
                        if not thread_id or not existing_thread:
                            thread_id = chat_store.create_thread(
                                workspace=cfg.active_workspace, model=cfg.llm_model
                            )["thread_id"]
                        last_saved = (existing_thread.get("messages") or [])[-1] if (existing_thread and existing_thread.get("messages")) else None
                        skip_user_save = bool(
                            req.findings
                            and last_saved
                            and last_saved.get("role") == "user"
                            and last_saved.get("content") == stored_q
                        )
                        if not skip_user_save:
                            chat_store.add_message(thread_id, "user", stored_q)
                        yield _sse_frame("thread", {"thread_id": thread_id})

                    agent = rt.create_agent(cfg, store, memory_store=mem_store)
                    for ev in run_research_stream(
                        agent,
                        effective_q,
                        plan,
                        history=effective_history,
                        attachment_context=att_ctx,
                        images=att_images,
                        doc_ids=[] if vault_locked else req.doc_ids,
                        cancel_event=cancel_event,
                        run_id=run_id,
                        prefilled_findings=req.findings,
                        custom_instruction=req.custom_instruction,
                    ):
                        ev_type = ev["type"]
                        if ev_type == "done":
                            res = ev["result"]
                            sources = serialize_sources(res.retrieved_chunks)
                            cite_check = (
                                verify_citations(
                                    res.answer, sources, reranker=rt.get_reranker(cfg)
                                )
                                if sources
                                else None
                            )
                            trust_cal = (
                                calibrate_trust_score(
                                    sources,
                                    cite_check,
                                    logprobs=getattr(res, "logprobs", None),
                                    min_rerank_score=cfg.min_rerank_score,
                                )
                                if sources
                                else None
                            )
                            done_findings = list(ev.get("findings") or [])
                            done_plan = ev.get("plan") or plan.to_dict()
                            done_followups = list(ev.get("followups") or [])
                            saved_msg_id = ""
                            if chat_store is not None:
                                saved_msg = chat_store.add_message(
                                    thread_id,
                                    "assistant",
                                    res.answer,
                                    thinking=res.thinking,
                                    mode="research",
                                    provider=res.provider,
                                    model=cfg.llm_model,
                                    tool_calls=[],
                                    sources=sources,
                                    web_sources=list(getattr(res, "web_sources", None) or []),
                                    research_meta=_compact_research_meta(
                                        req.question, done_plan, done_findings, done_followups
                                    ),
                                    top_rerank_score=res.top_rerank_score,
                                    latency_s=res.latency_s,
                                )
                                saved_msg_id = saved_msg["msg_id"]
                            yield _sse_frame(
                                "done",
                                {
                                    "thread_id": thread_id,
                                    "msg_id": saved_msg_id,
                                    "run_id": run_id,
                                    "answer": res.answer,
                                    "thinking": res.thinking,
                                    "mode": "research",
                                    "provider": res.provider,
                                    "model": cfg.llm_model,
                                    "workspace": cfg.active_workspace,
                                    "tool_calls": [],
                                    "top_rerank_score": round(res.top_rerank_score, 4),
                                    "latency_s": round(res.latency_s, 3),
                                    "citation_verification": cite_check,
                                    "trust_calibration": trust_cal,
                                    "progress_steps": list(getattr(res, "progress_steps", None) or []),
                                    "auto_scoped": False,
                                    "auto_attributed_count": int(getattr(res, "auto_attributed_count", 0)),
                                    "web_sources": list(getattr(res, "web_sources", None) or []),
                                    "findings": list(ev.get("findings") or []),
                                    "plan": ev.get("plan") or plan.to_dict(),
                                    "followups": list(ev.get("followups") or []),
                                },
                            )
                            if not vault_locked:
                                _record_audit(
                                    "research",
                                    workspace=cfg.active_workspace,
                                    details={
                                        "thread_id": thread_id,
                                        "run_id": run_id,
                                        "model": cfg.llm_model,
                                        "depth": plan.depth,
                                        "source_count": len(sources),
                                        "web_source_count": len(getattr(res, "web_sources", None) or []),
                                    },
                                )
                        elif ev_type == "stopped":
                            partial_ans = str(ev.get("answer") or "")
                            partial_sources = list(ev.get("sources") or [])
                            partial_web = list(ev.get("web_sources") or [])
                            saved_id = ""
                            if partial_ans.strip() and chat_store is not None:
                                stop_findings = list(ev.get("findings") or [])
                                saved_msg = chat_store.add_message(
                                    thread_id,
                                    "assistant",
                                    partial_ans,
                                    thinking=str(ev.get("thinking") or ""),
                                    mode="research_stopped",
                                    provider=llm_provider.name,
                                    model=cfg.llm_model,
                                    tool_calls=[],
                                    sources=partial_sources,
                                    web_sources=partial_web,
                                    research_meta=_compact_research_meta(
                                        req.question, plan.to_dict(), stop_findings, []
                                    ),
                                    latency_s=float(ev.get("latency_s") or 0.0),
                                )
                                saved_id = saved_msg["msg_id"]
                            yield _sse_frame(
                                "stopped",
                                {
                                    "thread_id": thread_id,
                                    "msg_id": saved_id,
                                    "run_id": run_id,
                                    "answer": partial_ans,
                                    "thinking": str(ev.get("thinking") or ""),
                                    "findings": list(ev.get("findings") or []),
                                    "sources": partial_sources,
                                    "web_sources": partial_web,
                                    "progress_steps": list(ev.get("progress_steps") or []),
                                    "latency_s": float(ev.get("latency_s") or 0.0),
                                    "plan": plan.to_dict(),
                                },
                            )
                        else:
                            yield _sse_frame(
                                ev_type, {k: v for k, v in ev.items() if k != "type"}
                            )
                except EmbeddingMismatchError as exc:
                    if not locals().get("thread_event_sent", True) and locals().get("thread_id"):
                        thread_event_sent = True
                        yield _sse_frame("thread", {"thread_id": thread_id})
                    yield _sse_frame("error", {"detail": str(exc)})
                except Exception as exc:
                    if not locals().get("thread_event_sent", True) and locals().get("thread_id"):
                        thread_event_sent = True
                        yield _sse_frame("thread", {"thread_id": thread_id})
                    yield _sse_frame("error", {"detail": str(exc) or type(exc).__name__})
                finally:
                    agent_close = getattr(getattr(agent, "provider", None), "close", None)
                    if callable(agent_close):
                        agent_close()
                    if mem_store is not None:
                        mem_store.close()
                    if chat_store is not None:
                        chat_store.close()
                    if store is not None:
                        store.close()
            finally:
                clear_research_run(run_id)
                close_fn = getattr(llm_provider, "close", None) if llm_provider is not None else None
                if callable(close_fn):
                    close_fn()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # ---- Saved Chat Threads, Bookmarks, Export & Feedback ----

    @app.get("/api/threads")
    def list_threads(
        q: str = "",
        workspace: str | None = None,
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        cfg = rt.load_config()
        chat_store = rt.open_chat_store(cfg)
        try:
            items = chat_store.list_threads(query=q, workspace=workspace, limit=limit)
            return {"threads": items}
        finally:
            chat_store.close()

    @app.post("/api/threads")
    def create_thread(req: ThreadCreateRequest) -> dict[str, Any]:
        cfg = rt.load_config()
        ws = _normalize_ws_or_400(req.workspace) or cfg.active_workspace
        chat_store = rt.open_chat_store(cfg)
        try:
            return chat_store.create_thread(
                title=req.title,
                workspace=ws,
                model=req.model or cfg.llm_model,
            )
        finally:
            chat_store.close()

    @app.get("/api/threads/{thread_id}")
    def get_thread(thread_id: str) -> dict[str, Any]:
        cfg = rt.load_config()
        chat_store = rt.open_chat_store(cfg)
        try:
            t = chat_store.get_thread(thread_id)
            if not t:
                raise HTTPException(status_code=404, detail="Thread not found.")
            return t
        finally:
            chat_store.close()

    @app.patch("/api/threads/{thread_id}")
    def rename_thread(thread_id: str, req: ThreadRenameRequest) -> dict[str, Any]:
        cfg = rt.load_config()
        chat_store = rt.open_chat_store(cfg)
        try:
            if not chat_store.rename_thread(thread_id, req.title):
                raise HTTPException(status_code=404, detail="Thread not found.")
            return chat_store.get_thread(thread_id) or {"thread_id": thread_id}
        finally:
            chat_store.close()

    @app.delete("/api/threads/{thread_id}")
    def delete_thread(thread_id: str) -> dict[str, Any]:
        cfg = rt.load_config()
        chat_store = rt.open_chat_store(cfg)
        try:
            if not chat_store.delete_thread(thread_id):
                raise HTTPException(status_code=404, detail="Thread not found.")
            return {"deleted": True, "thread_id": thread_id}
        finally:
            chat_store.close()

    @app.get("/api/threads/{thread_id}/export")
    def export_thread(
        thread_id: str,
        format: str = Query(default="md"),
        bookmarked_only: bool = Query(default=False),
    ) -> Response:
        fmt = format.strip().lower()
        if fmt not in {"md", "docx", "pdf"}:
            raise HTTPException(status_code=400, detail="format must be md, docx, or pdf")
        cfg = rt.load_config()
        chat_store = rt.open_chat_store(cfg)
        try:
            thread = chat_store.get_thread(thread_id)
            if not thread:
                raise HTTPException(status_code=404, detail="Thread not found.")
        finally:
            chat_store.close()

        slug = f"research_{_sanitize_export_slug(thread_id)}"
        try:
            hooked = run_before_export(
                {
                    "thread": thread,
                    "format": fmt,
                    "bookmarked_only": bookmarked_only,
                    "compliance_banner": None,
                    "compliance_footer": None,
                },
                {
                    "workspace": thread.get("workspace", cfg.active_workspace),
                    "license_key": cfg.license_key,
                    "model": cfg.llm_model,
                    "config_file": str(cfg.config_file),
                },
            )
        except ProFeatureRequiredError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        export_thread_data = hooked.get("thread", thread)
        banner = hooked.get("compliance_banner")
        footer = hooked.get("compliance_footer")
        _record_audit(
            "export",
            workspace=thread.get("workspace", cfg.active_workspace),
            details={"thread_id": thread_id, "format": fmt, "bookmarked_only": bookmarked_only},
        )
        if fmt == "md":
            content = export_thread_markdown(
                export_thread_data,
                bookmarked_only=bookmarked_only,
                compliance_banner=banner,
                compliance_footer=footer,
            )
            return Response(
                content=content.encode("utf-8"),
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{slug}.md"'},
            )
        if fmt == "docx":
            data = export_thread_docx(
                export_thread_data,
                bookmarked_only=bookmarked_only,
                compliance_banner=banner,
                compliance_footer=footer,
            )
            return Response(
                content=data,
                media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                headers={"Content-Disposition": f'attachment; filename="{slug}.docx"'},
            )
        data = export_thread_pdf(
            export_thread_data,
            bookmarked_only=bookmarked_only,
            compliance_banner=banner,
            compliance_footer=footer,
        )
        return Response(
            content=data,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{slug}.pdf"'},
        )

    @app.post("/api/messages/{msg_id}/bookmark")
    def toggle_bookmark(
        msg_id: str,
        req: BookmarkRequest | None = None,
    ) -> dict[str, Any]:
        cfg = rt.load_config()
        chat_store = rt.open_chat_store(cfg)
        try:
            updated = chat_store.set_bookmark(
                msg_id, req.bookmarked if req is not None else None
            )
            if not updated:
                raise HTTPException(status_code=404, detail="Message not found.")
            return updated
        finally:
            chat_store.close()

    @app.get("/api/bookmarks")
    def list_bookmarks(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        cfg = rt.load_config()
        chat_store = rt.open_chat_store(cfg)
        try:
            return {"bookmarks": chat_store.list_bookmarks(limit=limit)}
        finally:
            chat_store.close()

    @app.post("/api/messages/{msg_id}/feedback")
    def submit_feedback(msg_id: str, req: FeedbackRequest) -> dict[str, Any]:
        cfg = rt.load_config()
        chat_store = rt.open_chat_store(cfg)
        try:
            updated = chat_store.set_feedback(
                msg_id,
                req.rating,
                corrected_answer=req.corrected_answer,
                note=req.note,
            )
            if not updated:
                raise HTTPException(status_code=404, detail="Message not found.")
            return updated
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            chat_store.close()

    # ---- Batch Structured Extraction ----

    @app.post("/api/extract")
    def extract_endpoint(req: ExtractRequest) -> dict[str, Any]:
        cfg = rt.load_config(
            active_workspace=_normalize_ws_or_400(req.workspace),
            provider=req.provider,
            llm_model=req.model,
        )
        policy = get_active_policy_overrides(cfg)
        allowed_models = policy["allowed_models"]
        requested_model = (req.model or "").strip()
        if allowed_models and (
            (requested_model and requested_model not in allowed_models)
            or cfg.llm_model not in allowed_models
        ):
            bad_model = requested_model or cfg.llm_model
            raise HTTPException(
                status_code=403,
                detail=f"Model '{bad_model}' is not permitted by IT policy allowed_models.",
            )
        store = rt.open_store(cfg, cfg.active_workspace)
        prov = rt.create_provider(cfg)
        try:
            if store.total_chunks() == 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"Workspace '{cfg.active_workspace}' has no indexed chunks.",
                )
            out = batch_extract(
                store=store,
                embedder=rt.create_embedder(cfg),
                reranker=rt.get_reranker(cfg),
                provider=prov,
                config=cfg,
                fields=req.fields,
                instructions=req.instructions,
                doc_ids=req.doc_ids,
                max_docs=None,
            )
            _record_audit(
                "extract",
                workspace=cfg.active_workspace,
                details={"fields": req.fields, "extracted_docs": out.get("extracted_docs", 0)},
            )
            return out
        except EmbeddingMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except _PROVIDER_EXC as exc:
            low_msg = str(exc).lower()
            code = 503 if ("connect" in low_msg or "unavailable" in low_msg) else 502
            raise HTTPException(status_code=code, detail=str(exc) or "Provider error.") from exc
        finally:
            close_fn = getattr(prov, "close", None)
            if callable(close_fn):
                close_fn()
            store.close()

    # ---- EU AI Act Article 50 Compliance Output Path Map ----

    @app.get("/api/compliance/output-path-map")
    def compliance_output_path_map_endpoint() -> dict[str, Any]:
        cfg = rt.load_config()
        store = rt.open_store(cfg, cfg.active_workspace)
        try:
            return build_output_path_map(cfg, store)
        finally:
            store.close()

    # ---- Fine-Tuning Dataset & Unsloth Notebook Export ----

    @app.get("/api/finetune/stats")
    def finetune_stats(include_high_conf_traces: bool = False) -> dict[str, Any]:
        cfg = rt.load_config()
        chat_store = rt.open_chat_store(cfg)
        try:
            data = collect_training_data(
                chat_store,
                cfg.logs_dir,
                include_high_conf_traces=include_high_conf_traces,
            )
            feedback_items = chat_store.list_feedback_records()
            return {
                "sft_count": len(data["sft"]),
                "dpo_count": len(data["dpo"]),
                "grpo_count": len(data["grpo"]),
                "feedback_items": [
                    {
                        "msg_id": r["msg_id"],
                        "question": r.get("question", ""),
                        "rating": r.get("feedback_rating", 0),
                        "has_correction": bool(r.get("corrected_answer")),
                        "workspace": r.get("workspace", "default"),
                    }
                    for r in feedback_items[-20:]
                ],
            }
        finally:
            chat_store.close()

    @app.post("/api/finetune/export")
    def finetune_export(req: FinetuneExportRequest) -> Response:
        cfg = rt.load_config()
        chat_store = rt.open_chat_store(cfg)
        try:
            zip_bytes, _ = build_finetune_bundle_zip(
                chat_store,
                cfg.logs_dir,
                mode=req.mode,
                base_model=req.base_model,
                include_high_conf_traces=req.include_high_conf_traces,
            )
            return Response(
                content=zip_bytes,
                media_type="application/zip",
                headers={
                    "Content-Disposition": 'attachment; filename="nullis_unsloth_bundle.zip"'
                },
            )
        finally:
            chat_store.close()

    # ---- Evaluation ----

    @app.post("/api/citations/verify")
    def verify_citations_endpoint(req: CiteVerifyRequest) -> dict[str, Any]:
        cfg = rt.load_config()
        return verify_citations(req.answer, req.sources, reranker=rt.get_reranker(cfg))

    @app.post("/api/verify-spans")
    def verify_spans_endpoint(req: VerifySpansRequest) -> dict[str, Any]:
        context = "\n\n".join(
            str(s.get("text") or s.get("preview") or "")
            for s in (req.sources or [])
            if isinstance(s, dict)
        )
        verifier = get_neural_span_verifier(req.model)
        return verifier.verify_spans(
            context,
            req.answer,
            threshold=req.threshold,
            allow_download=req.allow_download,
        )

    @app.get("/api/eval/sets")
    def list_eval_sets() -> dict[str, Any]:
        eval_dir = resolve_bundled_eval_dir()
        if not eval_dir.exists():
            return {"sets": []}
        valid_sets: list[Path] = []
        for p in sorted(eval_dir.glob("*.json")):
            if p.name.startswith("results_"):
                continue
            try:
                parsed = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            q_list = parsed.get("questions") if isinstance(parsed, dict) else parsed
            if (
                isinstance(q_list, list)
                and len(q_list) > 0
                and all(isinstance(x, dict) and "question" in x for x in q_list[:3])
            ):
                valid_sets.append(p)
        valid_sets.sort(key=lambda p: (0 if p.name == "sample_questions.json" else 1, p.name.lower()))
        return {"sets": [str(p) for p in valid_sets]}

    @app.get("/api/eval/performance")
    def get_eval_performance() -> dict[str, Any]:
        perf_path = resolve_bundled_eval_dir() / "results_performance.json"
        if not perf_path.exists():
            return {"available": False}
        try:
            data = json.loads(perf_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["available"] = True
                return data
        except Exception:
            pass
        return {"available": False}

    @app.post("/api/eval/run")
    def run_eval_endpoint(req: EvalRequest) -> dict[str, Any]:
        cfg = rt.load_config(
            active_workspace=_normalize_ws_or_400(req.workspace),
            provider=req.provider,
            llm_model=req.model,
            rag_mode=req.rag_mode,
            think=req.think,
        )
        allowed_models = get_active_policy_overrides(cfg).get("allowed_models") or []
        req_model = (req.model or "").strip()
        if allowed_models and (
            (req_model and req_model not in allowed_models)
            or cfg.llm_model not in allowed_models
        ):
            bad_model = req_model or cfg.llm_model
            raise HTTPException(
                status_code=403,
                detail=f"Model '{bad_model}' is not permitted by IT policy allowed_models.",
            )
        eval_path: Path | None = None
        parsed_file: Any = None
        if req.questions is None:
            eval_root = resolve_bundled_eval_dir().resolve()
            if req.eval_file:
                raw_path = Path(req.eval_file)
                cand = (
                    raw_path if raw_path.is_absolute() else (eval_root / raw_path.name if raw_path.parent == Path("eval") else (Path.cwd() / raw_path))
                ).resolve()
                if not cand.is_relative_to(eval_root) or cand.suffix.lower() != ".json":
                    raise HTTPException(
                        status_code=400,
                        detail="eval_file must be a .json file inside the eval/ directory.",
                    )
                eval_path = cand
            else:
                eval_path = eval_root / "sample_questions.json"
            if not eval_path.exists():
                raise HTTPException(
                    status_code=404, detail=f"Evaluation file not found: {eval_path}"
                )
            try:
                parsed_file = json.loads(eval_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid evaluation JSON file '{eval_path.name}': {exc}",
                ) from exc
            if (
                isinstance(parsed_file, dict)
                and isinstance(parsed_file.get("documents"), list)
                and isinstance(parsed_file.get("questions"), list)
            ):
                try:
                    return run_self_contained_eval(
                        rt,
                        parsed_file,
                        cfg=cfg,
                        compare_baseline=req.compare_baseline,
                    )
                except EmbeddingMismatchError as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                except _PROVIDER_EXC as exc:
                    low_msg = str(exc).lower()
                    code = 503 if ("connect" in low_msg or "unavailable" in low_msg) else 502
                    raise HTTPException(status_code=code, detail=str(exc) or "Provider error.") from exc

        store = rt.open_store(cfg, cfg.active_workspace)
        agent = None
        try:
            if store.total_chunks() == 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"Workspace '{cfg.active_workspace}' has no indexed chunks.",
                )
            agent = rt.create_agent(cfg, store)
            return run_evaluation(
                agent=agent,
                eval_file=eval_path,
                compare_baseline=req.compare_baseline,
                questions_data=req.questions,
                quiet=True,
            )
        except EmbeddingMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except _PROVIDER_EXC as exc:
            low_msg = str(exc).lower()
            code = 503 if ("connect" in low_msg or "unavailable" in low_msg) else 502
            raise HTTPException(status_code=code, detail=str(exc) or "Provider error.") from exc
        finally:
            agent_close = getattr(getattr(agent, "provider", None), "close", None)
            if callable(agent_close):
                agent_close()
            store.close()

    @app.get("/api/eval/pillars")
    def eval_list_pillars() -> dict[str, Any]:
        return {"pillars": list_pillar_benchmarks()}

    @app.post("/api/eval/pillars/run")
    def eval_run_pillars(req: PillarEvalRequest) -> dict[str, Any]:
        try:
            return run_four_pillar_benchmark(
                rt,
                pillars=req.pillars,
                compare_baseline=req.compare_baseline,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    # ---- Phase 9: Updates, Windows Shell Integration, Templates, Audit & License ----

    @app.get("/api/updates/check")
    def updates_check(repo: str | None = None) -> dict[str, Any]:
        cfg = rt.load_config()
        target_repo = repo if repo is not None else cfg.github_repo
        return check_for_updates(__version__, target_repo)

    @app.get("/api/system/integration")
    def system_integration_status() -> dict[str, Any]:
        return win_integration.get_integration_status()

    @app.post("/api/system/integration")
    def update_system_integration(req: IntegrationUpdateRequest) -> dict[str, Any]:
        try:
            if req.context_menu is not None:
                win_integration.set_context_menu(req.context_menu)
            if req.autostart is not None:
                win_integration.set_autostart(req.autostart)
            status_payload = win_integration.get_integration_status()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _record_audit(
            "system_integration",
            details={
                "context_menu": status_payload.get("context_menu_enabled"),
                "autostart": status_payload.get("autostart_enabled"),
            },
        )
        return status_payload

    @app.get("/api/templates")
    def get_templates() -> dict[str, Any]:
        cfg = rt.load_config()
        return {
            "active_template": get_template(
                cfg.active_template, license_key=cfg.license_key
            )["id"],
            "templates": list_templates(license_key=cfg.license_key),
            "pro_installed": is_pro_plugin_installed(),
        }

    @app.post("/api/templates/activate")
    def activate_template(req: TemplateActivateRequest) -> dict[str, Any]:
        cfg = rt.load_config()
        try:
            resolved = get_template(
                req.template_id,
                license_key=cfg.license_key,
                enforce_license=True,
            )
        except ProFeatureRequiredError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if resolved["id"] != req.template_id.strip().lower():
            raise HTTPException(
                status_code=404,
                detail=f"Unknown vertical template '{req.template_id}'.",
            )
        set_user_setting("active_template", resolved["id"], path=cfg.config_file)
        _record_audit("activate_template", details={"template_id": resolved["id"]})
        return {"active_template": resolved["id"], "template": resolved}

    @app.get("/api/audit")
    def get_audit_events(
        limit: int = Query(default=100, ge=1, le=500),
        action: str | None = None,
        workspace: str | None = None,
    ) -> dict[str, Any]:
        cfg = rt.load_config()
        audit_log = rt.open_audit_log(cfg)
        try:
            return {
                "integrity": audit_log.verify_chain(),
                "events": audit_log.list_events(
                    limit=limit, action=action, workspace=workspace
                ),
            }
        finally:
            audit_log.close()

    @app.get("/api/audit/verify")
    def verify_audit_chain() -> dict[str, Any]:
        cfg = rt.load_config()
        audit_log = rt.open_audit_log(cfg)
        try:
            return audit_log.verify_chain()
        finally:
            audit_log.close()

    @app.get("/api/audit/export")
    def export_audit_log(format: str = Query(default="csv")) -> Response:
        fmt = format.strip().lower()
        if fmt not in {"csv", "json"}:
            raise HTTPException(status_code=400, detail="format must be csv or json")
        cfg = rt.load_config()
        audit_log = rt.open_audit_log(cfg)
        try:
            payload = export_audit_log_report(
                audit_log, fmt, license_key=cfg.license_key
            )
            if fmt == "csv":
                return Response(
                    content=payload.encode("utf-8"),
                    media_type="text/csv; charset=utf-8",
                    headers={
                        "Content-Disposition": 'attachment; filename="nullis_audit_log.csv"'
                    },
                )
            return Response(
                content=payload.encode("utf-8"),
                media_type="application/json; charset=utf-8",
                headers={
                    "Content-Disposition": 'attachment; filename="nullis_audit_log.json"'
                },
            )
        except ProFeatureRequiredError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        finally:
            audit_log.close()

    @app.get("/api/license")
    def get_license_status() -> dict[str, Any]:
        cfg = rt.load_config()
        status_info = verify_license_key(cfg.license_key)
        status_info["has_key"] = bool(cfg.license_key)
        return status_info

    @app.post("/api/license")
    def set_license(req: LicenseActivateRequest) -> dict[str, Any]:
        cfg = rt.load_config()
        policy = get_active_policy_overrides(cfg)
        if "license_key" in set(policy.get("locked_settings", {}).keys()):
            raise HTTPException(
                status_code=403,
                detail="license_key is locked by IT policy.",
            )
        raw_key = req.license_key.strip()
        status_info = verify_license_key(raw_key)
        if raw_key and not status_info["valid"]:
            raise HTTPException(
                status_code=400,
                detail=status_info.get("error") or "Invalid license key.",
            )
        set_user_setting("license_key", raw_key, path=cfg.config_file)
        _record_audit(
            "license_update",
            details={"tier": status_info["tier"], "org": status_info["org"]},
        )
        status_info["has_key"] = bool(raw_key)
        return status_info

    app.state.plugin_routes = register_plugin_routes(app, rt)
    return app
