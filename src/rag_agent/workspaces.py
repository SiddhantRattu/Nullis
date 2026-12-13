"""Isolated multi-workspace management with legacy index migration."""

from __future__ import annotations

import re
import shutil
import time
from pathlib import Path
from typing import Any

from rag_agent.store import HybridStore

_WORKSPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def normalize_workspace_name(name: str) -> str:
    """Validate and normalize a workspace/collection name."""
    cleaned = name.strip().lower()
    if not _WORKSPACE_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid workspace name {name!r}. Use 1-64 chars of [a-z0-9_-], starting with alphanumeric."
        )
    return cleaned


class WorkspaceManager:
    """Manages isolated knowledge base workspaces under index_dir/<name>/."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def _migrate_legacy_default(self) -> None:
        """Move flat index/store.db + embeddings.npy into index/default/ once."""
        legacy_db = self.index_dir / "store.db"
        default_dir = self.index_dir / "default"
        default_db = default_dir / "store.db"
        if legacy_db.exists() and not default_db.exists():
            default_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(legacy_db), str(default_db))
            for suffix in ("-wal", "-shm"):
                sidecar = self.index_dir / f"store.db{suffix}"
                if sidecar.exists():
                    shutil.move(str(sidecar), str(default_dir / f"store.db{suffix}"))
            legacy_emb = self.index_dir / "embeddings.npy"
            if legacy_emb.exists():
                shutil.move(str(legacy_emb), str(default_dir / "embeddings.npy"))

    def workspace_path(self, name: str) -> Path:
        norm = normalize_workspace_name(name)
        if norm == "default":
            self._migrate_legacy_default()
        return self.index_dir / norm

    def create_workspace(self, name: str) -> Path:
        ws_dir = self.workspace_path(name)
        store = HybridStore(ws_dir)
        store.close()
        return ws_dir

    def delete_workspace(self, name: str) -> bool:
        ws_dir = self.workspace_path(name)
        if not ws_dir.exists():
            return False
        for attempt in range(3):
            try:
                shutil.rmtree(ws_dir)
                return True
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.08)
        return True

    def list_workspaces(self) -> list[dict[str, Any]]:
        self._migrate_legacy_default()
        workspaces: list[dict[str, Any]] = []
        for entry in sorted(self.index_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            if not (entry / "store.db").exists():
                continue
            store = HybridStore(entry)
            try:
                docs = store.list_documents()
                chunks = store.total_chunks()
                embed_model, embed_dim = store.get_embed_info()
            finally:
                store.close()
            workspaces.append(
                {
                    "name": entry.name,
                    "path": str(entry),
                    "doc_count": len(docs),
                    "chunk_count": chunks,
                    "embed_model": embed_model,
                    "embed_dim": embed_dim,
                }
            )
        return workspaces

    def open_store(self, name: str) -> HybridStore:
        ws_dir = self.workspace_path(name)
        return HybridStore(ws_dir)
