"""Debounced Watchdog folder watcher with per-file SHA-256 delta pre-filtering."""

from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from rag_agent.ingestion import SUPPORTED_EXTENSIONS, compute_sha256, discover_files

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
    """Manages Watchdog observers, SHA-256 delta filtering, and debounced workspace syncs."""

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
        self._file_hashes: dict[str, dict[str, str]] = {}
        self._skipped_events = 0
        self._timers: dict[str, threading.Timer] = {}
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=30)
        self._last_sync: dict[str, dict[str, Any]] = {}
        self._active = False

    def _seed_hashes_unlocked(self) -> None:
        seeded: dict[str, dict[str, str]] = {}
        for ws, folders in self._watched.items():
            ws_map: dict[str, str] = {}
            for folder in folders:
                for fpath in discover_files(Path(folder)):
                    try:
                        resolved = str(fpath.resolve())
                        ws_map[resolved] = compute_sha256(fpath)
                    except OSError:
                        continue
            seeded[ws] = ws_map
        self._file_hashes = seeded

    def start(self, watched_folders: dict[str, list[str]]) -> None:
        with self._lock:
            self._stop_unlocked()
            self._watched = {
                ws: [str(Path(f).resolve()) for f in folders if Path(f).exists()]
                for ws, folders in watched_folders.items()
            }
            self._seed_hashes_unlocked()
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
            ws_hashes = self._file_hashes.setdefault(workspace, {})
            skipped = False
            try:
                resolved_path = Path(file_path).resolve()
                key = str(resolved_path)
            except OSError:
                resolved_path = Path(file_path)
                key = file_path

            if event_type == "deleted":
                ws_hashes.pop(key, None)
            elif resolved_path.is_file():
                try:
                    new_sha = compute_sha256(resolved_path)
                    if ws_hashes.get(key) == new_sha:
                        skipped = True
                    else:
                        ws_hashes[key] = new_sha
                except OSError:
                    # File may be transiently locked right after write; let sync retry cleanly
                    pass

            self._recent_events.appendleft(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "workspace": workspace,
                    "event_type": event_type,
                    "path": file_path,
                    "skipped": skipped,
                }
            )
            if skipped:
                self._skipped_events += 1
                return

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
                "skipped_events": self._skipped_events,
                "tracked_files": {ws: len(h) for ws, h in self._file_hashes.items()},
            }
