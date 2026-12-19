"""Shared server runtime holding cached reranker, workspace locks, and factories."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from rag_agent.agent import RagAgent
from rag_agent.chat_store import ChatStore
from rag_agent.config import RagConfig, default_data_root, resolve_hf_models_dir
from rag_agent.embeddings import create_embedder
from rag_agent.enterprise import AuditLog
from rag_agent.geo_reference import GeoReferenceStore, resolve_geo_reference_db_path
from rag_agent.ingestion import SyncResult, sync_paths
from rag_agent.memory import MemoryStore
from rag_agent.plugins import apply_policy_overrides
from rag_agent.providers import create_provider
from rag_agent.providers.base import LLMProvider
from rag_agent.reranker import HfReranker
from rag_agent.store import HybridStore
from rag_agent.workspaces import WorkspaceManager, normalize_workspace_name


class ServerRuntime:
    """Thread-safe container for FastAPI request handlers and background syncs."""

    def __init__(
        self,
        *,
        config_path: Path | None = None,
        embedder_factory: Callable[[RagConfig], Any] | None = None,
        reranker_factory: Callable[[RagConfig], Any] | None = None,
        provider_factory: Callable[[RagConfig], LLMProvider] | None = None,
    ) -> None:
        self.config_path = config_path
        self._embedder_factory = embedder_factory or create_embedder
        self._reranker_factory = reranker_factory or HfReranker
        self._provider_factory = provider_factory or create_provider

        self._embedder_lock = threading.Lock()
        self._embedder: Any | None = None
        self._embedder_key: tuple[str, str, str] | None = None

        self._reranker_lock = threading.Lock()
        self._reranker: Any | None = None
        self._reranker_key: tuple[str, str] | None = None

        self._ws_locks_guard = threading.Lock()
        self._ws_locks: dict[str, threading.Lock] = {}

        self._geo_ref_lock = threading.Lock()
        self._geo_ref_store: GeoReferenceStore | None = None
        self._geo_ref_path: Path | None = None

    def load_config(self, **overrides: Any) -> RagConfig:
        cfg = RagConfig.load(config_path=self.config_path, **overrides)
        apply_policy_overrides(cfg)
        cfg.ensure_dirs()
        return cfg

    def get_workspace_lock(self, workspace: str) -> threading.Lock:
        norm = normalize_workspace_name(workspace)
        with self._ws_locks_guard:
            if norm not in self._ws_locks:
                self._ws_locks[norm] = threading.Lock()
            return self._ws_locks[norm]

    def get_reranker(self, cfg: RagConfig) -> Any:
        key = (cfg.reranker_model, cfg.reranker_device)
        with self._reranker_lock:
            if self._reranker is None or self._reranker_key != key:
                self._reranker = self._reranker_factory(cfg)
                self._reranker_key = key
            return self._reranker

    def create_embedder(self, cfg: RagConfig) -> Any:
        if self._embedder_factory is not create_embedder:
            return self._embedder_factory(cfg)
        key = (cfg.embed_provider, cfg.embed_model, cfg.embed_device, cfg.ollama_host)
        with self._embedder_lock:
            if self._embedder is None or self._embedder_key != key:
                self._embedder = create_embedder(cfg)
                self._embedder_key = key
            return self._embedder

    def create_provider(self, cfg: RagConfig) -> LLMProvider:
        return self._provider_factory(cfg)

    def open_store(self, cfg: RagConfig, workspace: str | None = None) -> HybridStore:
        ws_name = normalize_workspace_name(workspace or cfg.active_workspace)
        return WorkspaceManager(cfg.index_dir).open_store(ws_name)

    def open_chat_store(self, cfg: RagConfig) -> ChatStore:
        return ChatStore(cfg.index_dir / "chats.db")

    def open_audit_log(self, cfg: RagConfig) -> AuditLog:
        return AuditLog(cfg.index_dir / "audit.db")

    def open_memory_store(self, cfg: RagConfig) -> MemoryStore:
        return MemoryStore(cfg.index_dir / "memory.db")

    def get_geo_reference_store(self, cfg: RagConfig) -> GeoReferenceStore:
        """Return a cached thread-safe GeoReferenceStore for the configured SQLite DB path."""
        target = resolve_geo_reference_db_path(getattr(cfg, "geo_reference_db_path", ""))
        with self._geo_ref_lock:
            if self._geo_ref_store is None or self._geo_ref_path != target:
                if self._geo_ref_store is not None:
                    self._geo_ref_store.close()
                self._geo_ref_store = GeoReferenceStore(target)
                self._geo_ref_path = target
            elif not self._geo_ref_store.is_ready() and target.is_file():
                self._geo_ref_store.close()
                self._geo_ref_store = GeoReferenceStore(target)
            return self._geo_ref_store

    @staticmethod
    def _probe_apex_sidecar(endpoint: str, timeout_s: float = 0.35) -> bool:
        raw = str(endpoint or "http://127.0.0.1:8088/v1").strip().rstrip("/")
        if not raw:
            return False
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        if host == "localhost":
            raw = raw.replace("://localhost", "://127.0.0.1", 1)
        try:
            with httpx.Client(timeout=timeout_s, trust_env=False) as client:
                resp = client.get(f"{raw}/models")
                return resp.status_code == 200
        except Exception:
            return False

    def get_geo_status(self, cfg: RagConfig, *, probe_apex: bool = True) -> dict[str, Any]:
        """Return live readiness across Geo Reference DB, Apex-135M sidecar/GGUF, and Geo-4B."""
        ref_store = self.get_geo_reference_store(cfg)
        ref_ready = ref_store.is_ready()
        ref_count = ref_store.row_count() if ref_ready else 0

        models_dir = resolve_hf_models_dir(cfg)
        apex_onnx_filename = "nullis_apex_geo_135m_int8.onnx"
        apex_onnx_path = models_dir / apex_onnx_filename
        apex_onnx_installed = apex_onnx_path.is_file()

        apex_filename = "nullis-apex-geo-135m-q8_0.gguf"
        apex_gguf_path = models_dir / apex_filename
        apex_gguf_installed = apex_gguf_path.is_file()
        endpoint = str(getattr(cfg, "apex_sidecar_url", "http://127.0.0.1:8088/v1") or "http://127.0.0.1:8088/v1").rstrip("/")
        apex_sidecar_up = self._probe_apex_sidecar(endpoint) if (probe_apex and bool(cfg.enable_nullis_geo)) else False
        apex_ready = apex_onnx_installed or apex_gguf_installed or apex_sidecar_up

        geo4b_filename = "Nullis-Geo-4B-Q4_K_M.gguf"
        geo4b_path = models_dir / geo4b_filename
        geo4b_installed = geo4b_path.is_file()

        return {
            "enabled": bool(getattr(cfg, "enable_nullis_geo", False)),
            "engine_mode": str(getattr(cfg, "geo_engine_mode", "auto") or "auto"),
            "enable_apex_background": bool(getattr(cfg, "geo_enable_apex_background", True)),
            "reference_db": {
                "ready": ref_ready,
                "path": str(ref_store.db_path),
                "row_count": ref_count,
            },
            "apex_135m": {
                "ready": apex_ready,
                "installed": apex_onnx_installed or apex_gguf_installed,
                "onnx_installed": apex_onnx_installed,
                "onnx_path": str(apex_onnx_path),
                "repo_id": "siddhantrattu/Nullis-Apex-Geo-135M",
                "filename": apex_onnx_filename,
                "engine": "onnx",
                "status": "ready" if apex_ready else "available",
                "endpoint": endpoint,
                "gguf_installed": apex_gguf_installed,
                "gguf_path": str(apex_gguf_path),
                "sidecar_reachable": apex_sidecar_up,
            },
            "geo_4b": {
                "installed": geo4b_installed,
                "status": "ready" if geo4b_installed else "available",
                "repo_id": "siddhantrattu/Nullis-Geo-4B-GGUF",
                "filename": geo4b_filename,
                "path": str(geo4b_path),
            },
        }

    def warm_geo_runtime(self, cfg: RagConfig) -> dict[str, Any]:
        """Lazily initialize GeoReferenceStore and check Apex-135M readiness with zero restart."""
        return self.get_geo_status(cfg, probe_apex=True)

    def close(self) -> None:
        """Close cached runtime resources such as GeoReferenceStore."""
        with self._geo_ref_lock:
            if self._geo_ref_store is not None:
                self._geo_ref_store.close()
                self._geo_ref_store = None
                self._geo_ref_path = None

    def create_agent(
        self,
        cfg: RagConfig,
        store: HybridStore,
        memory_store: MemoryStore | None = None,
    ) -> RagAgent:
        geo_ref_store = self.get_geo_reference_store(cfg) if bool(getattr(cfg, "enable_nullis_geo", False)) else None
        return RagAgent(
            config=cfg,
            store=store,
            embedder=self.create_embedder(cfg),
            reranker=self.get_reranker(cfg),
            provider=self.create_provider(cfg),
            memory_store=memory_store,
            geo_reference_store=geo_ref_store,
        )

    def sync_workspace(
        self,
        workspace: str,
        paths: list[Path],
        *,
        force: bool = False,
        prune: bool = True,
        enable_ocr: bool | None = None,
        enable_vision_parsing: bool | None = None,
        enable_contextual_summaries: bool | None = None,
    ) -> SyncResult:
        norm = normalize_workspace_name(workspace)
        cfg = self.load_config(
            active_workspace=norm,
            enable_ocr=enable_ocr,
            enable_vision_parsing=enable_vision_parsing,
            enable_contextual_summaries=enable_contextual_summaries,
        )
        lock = self.get_workspace_lock(norm)
        with lock:
            store = self.open_store(cfg, norm)
            try:
                embedder = self.create_embedder(cfg)
                provider = (
                    self.create_provider(cfg)
                    if (
                        cfg.enable_vision_parsing
                        or cfg.enable_contextual_summaries
                        or (cfg.enable_ocr and cfg.ocr_engine == "ollama")
                    )
                    else None
                )
                try:
                    return sync_paths(
                        paths,
                        store,
                        embedder,
                        cfg,
                        force=force,
                        prune=prune,
                        provider=provider,
                    )
                finally:
                    close_fn = getattr(provider, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
            finally:
                store.close()

    def reindex_workspace(self, workspace: str) -> dict[str, Any]:
        """Re-embed all existing chunks in a workspace using the currently configured embedder."""
        norm = normalize_workspace_name(workspace)
        cfg = self.load_config(active_workspace=norm)
        lock = self.get_workspace_lock(norm)
        with lock:
            store = self.open_store(cfg, norm)
            try:
                embedder = self.create_embedder(cfg)
                return store.reembed_all(embedder, cfg.embed_model)
            finally:
                store.close()
