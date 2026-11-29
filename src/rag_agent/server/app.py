"""FastAPI application exposing Nullis (Local Hybrid RAG & Agentic Loop) over localhost:8420."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_agent import __version__, win_integration
from rag_agent.agent import serialize_sources
from rag_agent.citefix import verify_citations
from rag_agent.embeddings import ONNX_EMBED_PRESETS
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
)
from rag_agent.export import export_thread_docx, export_thread_markdown, export_thread_pdf
from rag_agent.extractor import batch_extract
from rag_agent.finetune import build_finetune_bundle_zip, collect_training_data
from rag_agent.ingestion import SUPPORTED_EXTENSIONS, sync_paths
from rag_agent.plugins import (
    ProFeatureRequiredError,
    get_active_policy_overrides,
    get_plugin_ui_modules,
    is_pro_plugin_installed,
    register_plugin_routes,
    run_before_export,
)
from rag_agent.providers import create_provider
from rag_agent.server.hardware import inspect_hardware, provision_ollama_kv_cache
from rag_agent.server.runtime import ServerRuntime
from rag_agent.server.watcher import FolderWatcherManager
from rag_agent.settings import (
    SETTINGS_KEYS,
    load_user_settings,
    reset_user_settings,
    save_user_settings,
    set_user_setting,
)
from rag_agent.store import EmbeddingMismatchError
from rag_agent.updater import check_for_updates
from rag_agent.workspaces import WorkspaceManager, normalize_workspace_name


class ProviderTestRequest(BaseModel):
    provider: str | None = None
    ollama_host: str | None = None
    openai_base_url: str | None = None
    openai_api_key: str | None = None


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
    question: str
    thread_id: str | None = None
    workspace: str | None = None
    history: list[dict[str, str]] | None = None
    provider: str | None = None
    model: str | None = None
    rag_mode: str | None = None
    assistant_mode: str = "rag"
    think: bool | None = None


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
    mode: str = "all"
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


class PillarEvalRequest(BaseModel):
    pillars: list[str] | None = None
    compare_baseline: bool = False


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
        if key in {"openai_api_key", "license_key"} and val:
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
            audit_log = rt.open_audit_log(cfg)
            audit_log.record(action, workspace=workspace, details=details)
        except Exception:
            pass
        finally:
            if audit_log is not None:
                audit_log.close()

    def _watcher_sync_cb(workspace: str, folders: list[Path]) -> dict[str, Any]:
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

    app = FastAPI(
        title="Nullis API",
        version=__version__,
        description="Nullis — Local Hybrid RAG (Ollama / OpenAI-compatible + BM25 + ONNX Reranker) API.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8420",
            "http://localhost:8420",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://localhost:3000",
            "tauri://localhost",
            "http://tauri.localhost",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    ui_dir = Path(__file__).resolve().parent.parent / "ui"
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
        return {
            "pro_installed": is_pro_plugin_installed(),
            "ui_modules": get_plugin_ui_modules(),
            "policy": get_active_policy_overrides(cfg),
        }

    @app.get("/api/onboarding")
    def onboarding_status() -> dict[str, Any]:
        cfg = rt.load_config()
        store = rt.open_store(cfg, cfg.active_workspace)
        try:
            doc_count = len(store.list_documents())
        finally:
            store.close()

        provider_ok = False
        model_names: list[str] = []
        try:
            llm_provider = rt.create_provider(cfg)
            model_names = [m.name for m in llm_provider.list_models(include_capabilities=False)]
            provider_ok = True
        except Exception:
            provider_ok = False

        has_llm = _model_present(cfg.llm_model, model_names) if provider_ok else False
        using_onnx_embed = (
            cfg.embed_provider.strip().lower() == "onnx"
            or cfg.embed_model.strip() in ONNX_EMBED_PRESETS
        )
        has_embed = (
            True
            if using_onnx_embed
            else (
                _model_present(cfg.embed_model, model_names)
                if (provider_ok and cfg.provider == "ollama")
                else provider_ok
            )
        )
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
        }

    @app.post("/api/onboarding/pull-model")
    def onboarding_pull_model(req: PullModelRequest) -> dict[str, Any]:
        import ollama

        cfg = rt.load_config()
        if cfg.provider != "ollama":
            raise HTTPException(
                status_code=400,
                detail="Pulling models is only supported when provider is 'ollama'.",
            )
        try:
            ollama.Client(host=cfg.ollama_host).pull(req.model, stream=False)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to pull '{req.model}': {exc}") from exc
        return {"ok": True, "model": req.model}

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

    @app.post("/api/providers/test")
    def test_provider(req: ProviderTestRequest) -> dict[str, Any]:
        cfg = rt.load_config(
            provider=req.provider,
            ollama_host=req.ollama_host,
            openai_base_url=req.openai_base_url,
            openai_api_key=req.openai_api_key,
        )
        t0 = time.perf_counter()
        try:
            llm_provider = (
                rt.create_provider(cfg)
                if req.provider is None
                and req.ollama_host is None
                and req.openai_base_url is None
                and req.openai_api_key is None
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

    # ---- Settings ----

    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        return _effective_settings_payload(rt)

    @app.patch("/api/settings")
    def patch_settings(updates: dict[str, Any]) -> dict[str, Any]:
        cfg = rt.load_config()
        cfg_path = cfg.config_file
        policy = get_active_policy_overrides(cfg)
        locked = policy["locked_settings"]
        allowed_models = policy["allowed_models"]
        for key, val in updates.items():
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
        for key, val in updates.items():
            try:
                set_user_setting(key, val, path=cfg_path)
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        if "watched_folders" in updates and enable_watcher:
            watcher.reload(rt.load_config().watched_folders)
        _record_audit("settings_change", details={"keys": sorted(updates.keys())})
        return _effective_settings_payload(rt)

    @app.post("/api/settings/reset")
    def reset_settings_endpoint() -> dict[str, Any]:
        cfg_path = rt.load_config().config_file
        reset_user_settings(cfg_path)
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
            deleted = ws_mgr.delete_workspace(norm)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Workspace '{norm}' not found.")
        if cfg.active_workspace == norm:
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

        saved_paths: list[Path] = []
        for uf in files:
            raw_name = Path(uf.filename or "").name
            if not raw_name:
                continue
            if Path(raw_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type for '{raw_name}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
                )
            dest = upload_dir / raw_name
            content = await uf.read()
            dest.write_bytes(content)
            saved_paths.append(dest)

        if not saved_paths:
            raise HTTPException(status_code=400, detail="No valid files uploaded.")

        try:
            res = rt.sync_workspace(
                norm,
                saved_paths,
                force=False,
                prune=False,
                enable_ocr=ocr,
                enable_vision_parsing=vision,
                enable_contextual_summaries=contextual,
            )
        except EmbeddingMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        _record_audit(
            "upload",
            workspace=norm,
            details={"files": [p.name for p in saved_paths], "indexed": res.indexed},
        )
        return {
            "workspace": norm,
            "uploaded_files": [p.name for p in saved_paths],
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
            try:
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

    # ---- Retrieval Diagnostics ----

    @app.post("/api/search")
    def search_endpoint(req: SearchRequest) -> dict[str, Any]:
        cfg = rt.load_config(
            active_workspace=normalize_workspace_name(req.workspace)
            if req.workspace
            else None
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

    # ---- Chat (Sync & SSE Streaming) ----

    @app.post("/api/chat")
    def chat_endpoint(req: ChatRequest) -> dict[str, Any]:
        cfg = rt.load_config(
            active_workspace=normalize_workspace_name(req.workspace)
            if req.workspace
            else None,
            provider=req.provider,
            llm_model=req.model,
            rag_mode=req.rag_mode,
            think=req.think,
        )
        a_mode = (req.assistant_mode or "rag").strip().lower()
        if a_mode not in {"rag", "general", "analyst"}:
            a_mode = "rag"

        store = rt.open_store(cfg, cfg.active_workspace)
        chat_store = rt.open_chat_store(cfg)
        mem_store = rt.open_memory_store(cfg)
        try:
            if a_mode == "rag" and store.total_chunks() == 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"Workspace '{cfg.active_workspace}' has no indexed chunks.",
                )
            thread_id = req.thread_id
            if not thread_id or not chat_store.get_thread(thread_id):
                thread_id = chat_store.create_thread(
                    workspace=cfg.active_workspace, model=cfg.llm_model
                )["thread_id"]
            chat_store.add_message(thread_id, "user", req.question)

            agent = rt.create_agent(cfg, store, memory_store=mem_store)
            res = agent.ask(
                req.question, history=req.history, assistant_mode=a_mode
            )
            sources = serialize_sources(res.retrieved_chunks)
            cite_check = (
                verify_citations(res.answer, sources, reranker=rt.get_reranker(cfg))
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
            }
        except EmbeddingMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        finally:
            mem_store.close()
            chat_store.close()
            store.close()

    @app.post("/api/chat/stream")
    def chat_stream_endpoint(req: ChatRequest) -> StreamingResponse:
        cfg = rt.load_config(
            active_workspace=normalize_workspace_name(req.workspace)
            if req.workspace
            else None,
            provider=req.provider,
            llm_model=req.model,
            rag_mode=req.rag_mode,
            think=req.think,
        )
        a_mode = (req.assistant_mode or "rag").strip().lower()
        if a_mode not in {"rag", "general", "analyst"}:
            a_mode = "rag"

        def event_generator():
            store = rt.open_store(cfg, cfg.active_workspace)
            chat_store = rt.open_chat_store(cfg)
            mem_store = rt.open_memory_store(cfg)
            try:
                if a_mode == "rag" and store.total_chunks() == 0:
                    yield _sse_frame(
                        "error",
                        {
                            "detail": f"Workspace '{cfg.active_workspace}' has no indexed chunks."
                        },
                    )
                    return

                thread_id = req.thread_id
                if not thread_id or not chat_store.get_thread(thread_id):
                    thread_id = chat_store.create_thread(
                        workspace=cfg.active_workspace, model=cfg.llm_model
                    )["thread_id"]
                chat_store.add_message(thread_id, "user", req.question)

                agent = rt.create_agent(cfg, store, memory_store=mem_store)
                for ev in agent.ask_stream(
                    req.question, history=req.history, assistant_mode=a_mode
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
            except EmbeddingMismatchError as exc:
                yield _sse_frame("error", {"detail": str(exc)})
            except Exception as exc:
                yield _sse_frame("error", {"detail": str(exc)})
            finally:
                mem_store.close()
                chat_store.close()
                store.close()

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
        chat_store = rt.open_chat_store(cfg)
        try:
            ws = (
                normalize_workspace_name(req.workspace)
                if req.workspace
                else cfg.active_workspace
            )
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

        slug = f"research_{thread_id}"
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
            active_workspace=normalize_workspace_name(req.workspace)
            if req.workspace
            else None,
            provider=req.provider,
            llm_model=req.model,
        )
        store = rt.open_store(cfg, cfg.active_workspace)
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
                provider=rt.create_provider(cfg),
                config=cfg,
                fields=req.fields,
                instructions=req.instructions,
                doc_ids=req.doc_ids,
            )
            _record_audit(
                "extract",
                workspace=cfg.active_workspace,
                details={"fields": req.fields, "extracted_docs": out.get("extracted_docs", 0)},
            )
            return out
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except EmbeddingMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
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

    @app.get("/api/eval/sets")
    def list_eval_sets() -> dict[str, Any]:
        eval_dir = Path("eval")
        if not eval_dir.exists():
            return {"sets": []}
        sets = [
            str(p)
            for p in sorted(eval_dir.glob("*.json"))
            if not p.name.startswith("results_")
        ]
        return {"sets": sets}

    @app.post("/api/eval/run")
    def run_eval_endpoint(req: EvalRequest) -> dict[str, Any]:
        cfg = rt.load_config(
            active_workspace=normalize_workspace_name(req.workspace)
            if req.workspace
            else None,
            provider=req.provider,
            llm_model=req.model,
            rag_mode=req.rag_mode,
            think=req.think,
        )
        store = rt.open_store(cfg, cfg.active_workspace)
        try:
            if store.total_chunks() == 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"Workspace '{cfg.active_workspace}' has no indexed chunks.",
                )
            agent = rt.create_agent(cfg, store)
            eval_path = Path(req.eval_file) if req.eval_file else Path("eval/sample_questions.json")
            if req.questions is None and not eval_path.exists():
                raise HTTPException(
                    status_code=404, detail=f"Evaluation file not found: {eval_path}"
                )
            return run_evaluation(
                agent=agent,
                eval_file=eval_path if req.questions is None else None,
                compare_baseline=req.compare_baseline,
                questions_data=req.questions,
                quiet=True,
            )
        except EmbeddingMismatchError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        finally:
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
