"""Windows Explorer context menu, login autostart, and quick-add integration."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Protocol

from rag_agent.config import RagConfig, is_packaged_windows_app
from rag_agent.embeddings import create_embedder
from rag_agent.ingestion import sync_paths
from rag_agent.workspaces import WorkspaceManager, normalize_workspace_name

APP_NAME = "Nullis"
MENU_LABEL = "Add to Nullis"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
CONTEXT_MENU_EXTENSIONS: tuple[str, ...] = (
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".csv",
    ".md",
    ".txt",
)


class RegistryBackend(Protocol):
    """Minimal HKCU registry abstraction for testability."""

    def set_value(self, key_path: str, name: str, value: str) -> None: ...

    def get_value(self, key_path: str, name: str) -> str | None: ...

    def delete_value(self, key_path: str, name: str) -> bool: ...

    def key_exists(self, key_path: str) -> bool: ...

    def delete_tree(self, key_path: str) -> bool: ...


class _WinRegBackend:
    """User-scope (HKCU) Windows Registry wrapper (no admin UAC required)."""

    def __init__(self) -> None:
        import winreg

        self._winreg = winreg
        self._root = winreg.HKEY_CURRENT_USER

    def set_value(self, key_path: str, name: str, value: str) -> None:
        with self._winreg.CreateKeyEx(
            self._root, key_path, 0, self._winreg.KEY_SET_VALUE
        ) as key:
            self._winreg.SetValueEx(key, name, 0, self._winreg.REG_SZ, value)

    def get_value(self, key_path: str, name: str) -> str | None:
        try:
            with self._winreg.OpenKey(
                self._root, key_path, 0, self._winreg.KEY_READ
            ) as key:
                val, _ = self._winreg.QueryValueEx(key, name)
                return str(val)
        except OSError:
            return None

    def delete_value(self, key_path: str, name: str) -> bool:
        try:
            with self._winreg.OpenKey(
                self._root, key_path, 0, self._winreg.KEY_SET_VALUE
            ) as key:
                self._winreg.DeleteValue(key, name)
            return True
        except OSError:
            return False

    def key_exists(self, key_path: str) -> bool:
        try:
            with self._winreg.OpenKey(
                self._root, key_path, 0, self._winreg.KEY_READ
            ):
                return True
        except OSError:
            return False

    def delete_tree(self, key_path: str) -> bool:
        try:
            with self._winreg.OpenKey(
                self._root, key_path, 0, self._winreg.KEY_READ | self._winreg.KEY_WRITE
            ) as key:
                while True:
                    try:
                        sub = self._winreg.EnumKey(key, 0)
                    except OSError:
                        break
                    self.delete_tree(f"{key_path}\\{sub}")
            self._winreg.DeleteKey(self._root, key_path)
            return True
        except OSError:
            return False


def _default_project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _resolve_backend(registry: RegistryBackend | None) -> RegistryBackend | None:
    if registry is not None:
        return registry
    if os.name != "nt":
        return None
    return _WinRegBackend()


def build_quick_add_command(project_root: Path | None = None) -> str:
    """Build the Explorer shell command invoking `quick-add "%1"`."""
    if getattr(sys, "frozen", False):
        return f'"{sys.executable}" quick-add "%1"'
    root = project_root or _default_project_root()
    py = Path(sys.executable)
    pythonw = py.with_name("pythonw.exe")
    runner = pythonw if pythonw.exists() else py
    return f'"{runner}" -m rag_agent quick-add "%1" --project-root "{root}"'


def build_autostart_command(project_root: Path | None = None) -> str:
    """Build the HKCU Run command to start Local Hybrid RAG at Windows login."""
    if getattr(sys, "frozen", False):
        return f'"{sys.executable}" desktop'
    root = project_root or _default_project_root()
    launcher = root / "launch_app.ps1"
    if launcher.exists():
        return (
            f'powershell.exe -WindowStyle Hidden -ExecutionPolicy Bypass -File "{launcher}"'
        )
    return f'"{sys.executable}" -m rag_agent desktop'


def _shell_keys() -> list[str]:
    keys = [
        rf"Software\Classes\SystemFileAssociations\{ext}\shell\{APP_NAME}"
        for ext in CONTEXT_MENU_EXTENSIONS
    ]
    keys.append(rf"Software\Classes\Directory\shell\{APP_NAME}")
    return keys


def get_integration_status(
    *,
    registry: RegistryBackend | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Return current Windows Explorer context menu and login autostart state."""
    backend = _resolve_backend(registry)
    quick_cmd = build_quick_add_command(project_root)
    auto_cmd = build_autostart_command(project_root)

    if backend is None:
        return {
            "supported": False,
            "context_menu_enabled": False,
            "autostart_enabled": False,
            "extensions": list(CONTEXT_MENU_EXTENSIONS),
            "quick_add_command": quick_cmd,
            "autostart_command": auto_cmd,
        }

    dir_cmd_key = rf"Software\Classes\Directory\shell\{APP_NAME}\command"
    ctx_enabled = backend.key_exists(dir_cmd_key)
    auto_enabled = backend.get_value(RUN_KEY, APP_NAME) is not None
    return {
        "supported": True,
        "context_menu_enabled": ctx_enabled,
        "autostart_enabled": auto_enabled,
        "extensions": list(CONTEXT_MENU_EXTENSIONS),
        "quick_add_command": quick_cmd,
        "autostart_command": auto_cmd,
    }


def set_context_menu(
    enabled: bool,
    *,
    registry: RegistryBackend | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Enable or disable the Explorer right-click 'Add to Local Hybrid RAG' menu."""
    backend = _resolve_backend(registry)
    if backend is None:
        raise RuntimeError("Windows Registry integration is only supported on Windows.")

    cmd = build_quick_add_command(project_root)
    for base_key in _shell_keys():
        if enabled:
            backend.set_value(base_key, "", MENU_LABEL)
            backend.set_value(f"{base_key}\\command", "", cmd)
        else:
            backend.delete_tree(base_key)
    return get_integration_status(registry=backend, project_root=project_root)


def set_autostart(
    enabled: bool,
    *,
    registry: RegistryBackend | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Enable or disable HKCU Run autostart on Windows login."""
    backend = _resolve_backend(registry)
    if backend is None:
        raise RuntimeError("Windows Registry autostart is only supported on Windows.")

    if enabled:
        backend.set_value(RUN_KEY, APP_NAME, build_autostart_command(project_root))
    else:
        backend.delete_value(RUN_KEY, APP_NAME)
    return get_integration_status(registry=backend, project_root=project_root)


def quick_add_path(
    path: Path,
    *,
    workspace: str | None = None,
    server_url: str = "http://127.0.0.1:8420",
    config_path: Path | None = None,
    project_root: Path | None = None,
    embedder_factory: Callable[[RagConfig], Any] | None = None,
) -> dict[str, Any]:
    """Ingest a file or folder via running local server API, falling back to direct sync."""
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Path not found: {resolved}")

    ws_override = normalize_workspace_name(workspace) if workspace else None
    cfg = RagConfig.load(config_path=config_path, active_workspace=ws_override)
    if project_root is not None and not is_packaged_windows_app():
        resolved_root = Path(project_root).resolve()
        if not os.getenv("RAG_INDEX_DIR"):
            cfg.index_dir = resolved_root / "index"
        if not os.getenv("RAG_LOGS_DIR"):
            cfg.logs_dir = resolved_root / "logs"
    cfg.ensure_dirs()
    target_ws = cfg.active_workspace

    # Prefer live local server so in-memory caches stay consistent
    base = server_url.rstrip("/")
    try:
        health_req = urllib.request.Request(f"{base}/api/health", method="GET")
        with urllib.request.urlopen(health_req, timeout=1.5) as resp:
            if resp.status == 200:
                payload = json.dumps(
                    {"paths": [str(resolved)], "force": False, "prune": False}
                ).encode("utf-8")
                sync_req = urllib.request.Request(
                    f"{base}/api/workspaces/{target_ws}/sync",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(sync_req, timeout=120.0) as sync_resp:
                    body = json.loads(sync_resp.read().decode("utf-8"))
                    return {
                        "mode": "api",
                        "workspace": target_ws,
                        "path": str(resolved),
                        "sync": body.get("sync", {}),
                    }
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")
        except OSError:
            pass
        if 400 <= exc.code < 500:
            raise RuntimeError(
                f"Server rejected quick-add (HTTP {exc.code}): {detail or exc.reason}"
            ) from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        pass

    # Fallback: direct local sync when desktop app/server is not running
    vault_meta = cfg.index_dir / "vault_meta.json"
    vault_locked = bool(list(cfg.index_dir.rglob("*.db.nlsv")))
    if not vault_locked and vault_meta.exists():
        try:
            vm = json.loads(vault_meta.read_text(encoding="utf-8"))
            vault_locked = bool(vm.get("sealed_files"))
        except Exception:
            vault_locked = True
    if vault_locked:
        raise RuntimeError("Workspace Vault is locked. Unlock Vault in Nullis before syncing files.")

    ws_mgr = WorkspaceManager(cfg.index_dir)
    store = ws_mgr.open_store(target_ws)
    try:
        embedder = (embedder_factory or create_embedder)(cfg)
        res = sync_paths([resolved], store, embedder, cfg, force=False, prune=False)
        return {
            "mode": "direct",
            "workspace": target_ws,
            "path": str(resolved),
            "sync": asdict(res),
        }
    finally:
        store.close()
