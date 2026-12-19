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
        self._pending_hashes: dict[str, dict[str, str | None]] = {}
        self._skipped_events = 0
        self._timers: dict[str, threading.Timer] = {}
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=30)
        self._last_sync: dict[str, dict[str, Any]] = {}
        self._watch_errors: list[str] = []
        self._generation = 0
        self._active = False

    def _compute_watched_hashes(self, watched: dict[str, list[str]]) -> dict[str, dict[str, str]]:
        seeded: dict[str, dict[str, str]] = {}
        for ws, folders in watched.items():
            ws_map: dict[str, str] = {}
            for folder in folders:
                for fpath in discover_files(Path(folder)):
                    try:
                        resolved = str(fpath.resolve())
                        ws_map[resolved] = compute_sha256(fpath)
                    except OSError:
                        continue
            seeded[ws] = ws_map
        return seeded

    def start(self, watched_folders: dict[str, list[str]]) -> None:
        normalized = {
            ws: [str(Path(f).resolve()) for f in folders if Path(f).exists()]
            for ws, folders in watched_folders.items()
        }
        seeded = self._compute_watched_hashes(normalized)
        with self._lock:
            self._stop_unlocked()
            self._generation += 1
            self._watched = normalized
            self._file_hashes = seeded
            self._pending_hashes = {}
            self._watch_errors = []
            has_targets = any(self._watched.values())
            if not has_targets:
                self._active = False
                return

            observer = Observer()
            scheduled_any = False
            for ws, folders in self._watched.items():
                handler = _WorkspaceEventHandler(ws, self._schedule_sync)
                for folder in folders:
                    try:
                        observer.schedule(handler, folder, recursive=True)
                        scheduled_any = True
                    except OSError as exc:
                        self._watch_errors.append(f"{folder}: {exc}")
            if not scheduled_any:
                self._active = False
                return
            try:
                observer.start()
            except OSError as exc:
                self._watch_errors.append(f"observer.start: {exc}")
                self._active = False
                return
            self._observer = observer
            self._active = True

    def reload(self, watched_folders: dict[str, list[str]]) -> None:
        self.start(watched_folders)

    def _stop_unlocked(self) -> None:
        self._generation += 1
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
        try:
            resolved_path = Path(file_path).resolve()
            key = str(resolved_path)
        except OSError:
            resolved_path = Path(file_path)
            key = file_path

        new_sha: str | None = None
        if event_type != "deleted" and resolved_path.is_file():
            try:
                new_sha = compute_sha256(resolved_path)
            except OSError:
                # File may be transiently locked right after write; let sync retry cleanly
                new_sha = None

        with self._lock:
            ws_hashes = self._file_hashes.get(workspace, {})
            ws_pending = self._pending_hashes.setdefault(workspace, {})
            skipped = False

            if event_type == "deleted":
                ws_pending[key] = None
            elif new_sha is not None:
                if key in ws_pending:
                    known_sha = ws_pending[key]
                else:
                    known_sha = ws_hashes.get(key)
                if known_sha == new_sha:
                    skipped = True
                else:
                    ws_pending[key] = new_sha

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
            gen = self._generation
            timer = threading.Timer(
                self.debounce_seconds, self._run_sync, args=(workspace, gen)
            )
            timer.daemon = True
            self._timers[workspace] = timer
            timer.start()

    def _run_sync(self, workspace: str, generation: int | None = None) -> None:
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            self._timers.pop(workspace, None)
            pending_batch = self._pending_hashes.pop(workspace, {})
            folders = [Path(f) for f in self._watched.get(workspace, [])]
        if not folders:
            return
        try:
            summary = self.sync_callback(workspace, folders)
            with self._lock:
                if generation is None or generation == self._generation:
                    if not summary.get("vault_locked"):
                        ws_hashes = self._file_hashes.setdefault(workspace, {})
                        for key, sha in pending_batch.items():
                            if sha is None:
                                ws_hashes.pop(key, None)
                            else:
                                ws_hashes[key] = sha
                    self._last_sync[workspace] = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "ok": True,
                        **summary,
                    }
        except Exception as exc:
            with self._lock:
                if generation is None or generation == self._generation:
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
                "watch_errors": list(self._watch_errors),
            }
