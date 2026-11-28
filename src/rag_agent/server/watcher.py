"""Debounced Watchdog folder watcher for automatic workspace syncing."""

from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from rag_agent.ingestion import SUPPORTED_EXTENSIONS

_IGNORED_PREFIXES = ("~$", ".")
_IGNORED_SUFFIXES = (".tmp", ".part", ".crdownload", ".swp")


def _is_relevant_path(raw_path: str) -> bool:
    p = Path(raw_path)
    name = p.name
    if not name:
        return False
    if any(name.startswith(pref) for pref in _IGNORED_PREFIXES):
        return False
    if any(name.lower().endswith(suf) for suf in _IGNORED_SUFFIXES):
        return False
    return p.suffix.lower() in SUPPORTED_EXTENSIONS


class _WorkspaceEventHandler(FileSystemEventHandler):
    def __init__(
        self,
        workspace: str,
        on_change: Callable[[str, str, str], None],
    ) -> None:
        super().__init__()
        self.workspace = workspace
        self.on_change = on_change

    def on_any_event(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        if event.event_type not in {"created", "modified", "deleted", "moved"}:
            return
        src = str(getattr(event, "src_path", "") or "")
        dest = str(getattr(event, "dest_path", "") or "")
        if _is_relevant_path(src) or (dest and _is_relevant_path(dest)):
            self.on_change(self.workspace, event.event_type, dest or src)


class FolderWatcherManager:
    """Manages Watchdog observers and debounced sync triggers across workspaces."""

    def __init__(
        self,
        sync_callback: Callable[[str, list[Path]], dict[str, Any]],
        debounce_seconds: float = 1.5,
    ) -> None:
        self.sync_callback = sync_callback
        self.debounce_seconds = debounce_seconds
        self._lock = threading.Lock()
        self._observer: Observer | None = None
        self._watched: dict[str, list[str]] = {}
        self._timers: dict[str, threading.Timer] = {}
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=30)
        self._last_sync: dict[str, dict[str, Any]] = {}
        self._active = False

    def start(self, watched_folders: dict[str, list[str]]) -> None:
        with self._lock:
            self._stop_unlocked()
            self._watched = {
                ws: [str(Path(f).resolve()) for f in folders if Path(f).exists()]
                for ws, folders in watched_folders.items()
            }
            has_targets = any(self._watched.values())
            if not has_targets:
                self._active = False
                return

            observer = Observer()
            for ws, folders in self._watched.items():
                handler = _WorkspaceEventHandler(ws, self._schedule_sync)
                for folder in folders:
                    observer.schedule(handler, folder, recursive=True)
            observer.start()
            self._observer = observer
            self._active = True

    def reload(self, watched_folders: dict[str, list[str]]) -> None:
        self.start(watched_folders)

    def _stop_unlocked(self) -> None:
        for timer in self._timers.values():
            timer.cancel()
        self._timers.clear()
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=3.0)
            self._observer = None
        self._active = False

    def stop(self) -> None:
        with self._lock:
            self._stop_unlocked()

    def _schedule_sync(self, workspace: str, event_type: str, file_path: str) -> None:
        with self._lock:
            self._recent_events.appendleft(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "workspace": workspace,
                    "event_type": event_type,
                    "path": file_path,
                }
            )
            prev = self._timers.pop(workspace, None)
            if prev is not None:
                prev.cancel()
            timer = threading.Timer(
                self.debounce_seconds, self._run_sync, args=(workspace,)
            )
            timer.daemon = True
            self._timers[workspace] = timer
            timer.start()

    def _run_sync(self, workspace: str) -> None:
        with self._lock:
            self._timers.pop(workspace, None)
            folders = [Path(f) for f in self._watched.get(workspace, [])]
        if not folders:
            return
        try:
            summary = self.sync_callback(workspace, folders)
            with self._lock:
                self._last_sync[workspace] = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "ok": True,
                    **summary,
                }
        except Exception as exc:
            with self._lock:
                self._last_sync[workspace] = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "ok": False,
                    "error": str(exc),
                }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._active,
                "watched_folders": dict(self._watched),
                "recent_events": list(self._recent_events),
                "last_sync": dict(self._last_sync),
            }
