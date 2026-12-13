"""Shared server runtime holding cached reranker, workspace locks, and factories."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

from rag_agent.agent import RagAgent
from rag_agent.chat_store import ChatStore
from rag_agent.config import RagConfig
from rag_agent.embeddings import create_embedder
from rag_agent.enterprise import AuditLog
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

    def create_agent(
        self,
        cfg: RagConfig,
        store: HybridStore,
        memory_store: MemoryStore | None = None,
    ) -> RagAgent:
        return RagAgent(
            config=cfg,
            store=store,
            embedder=self.create_embedder(cfg),
            reranker=self.get_reranker(cfg),
            provider=self.create_provider(cfg),
            memory_store=memory_store,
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
