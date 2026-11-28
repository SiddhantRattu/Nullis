"""Windows Desktop window (PyWebView) and System Tray launcher (pystray)."""

from __future__ import annotations

import threading
import time
import webbrowser
from typing import Any

import httpx
import uvicorn
from PIL import Image, ImageDraw

from rag_agent.server import create_app


def create_tray_image(size: int = 64) -> Image.Image:
    """Draw a crisp 64x64 RGBA monochrome Nullis system tray icon in memory."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pad = 4
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=14,
        fill=(10, 10, 10, 255),
        outline=(56, 56, 56, 255),
        width=2,
    )
    fg = (250, 250, 250, 255)
    mid = (180, 180, 180, 255)
    s = size / 64.0
    draw.polygon(
        [(32 * s, 15 * s), (49 * s, 23 * s), (32 * s, 31 * s), (15 * s, 23 * s)],
        fill=fg,
    )
    draw.line([(16 * s, 33 * s), (32 * s, 41 * s), (48 * s, 33 * s)], fill=mid, width=max(2, int(4 * s)))
    draw.line([(16 * s, 43 * s), (32 * s, 51 * s), (48 * s, 43 * s)], fill=fg, width=max(2, int(4 * s)))
    return img


class _BackgroundServer:
    """Runs FastAPI/Uvicorn on a daemon thread."""

    def __init__(self, host: str, port: int, enable_watcher: bool = True) -> None:
        self.host = host
        self.port = port
        self._config = uvicorn.Config(
            create_app(enable_watcher=enable_watcher),
            host=host,
            port=port,
            log_level="warning",
        )
        self._server = uvicorn.Server(self._config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def wait_ready(self, timeout: float = 25.0) -> bool:
        deadline = time.monotonic() + timeout
        url = f"http://{self.host}:{self.port}/api/health"
        with httpx.Client(timeout=1.5) as client:
            while time.monotonic() < deadline:
                if not self._thread.is_alive():
                    return False
                try:
                    resp = client.get(url)
                    if resp.status_code == 200:
                        return True
                except Exception:
                    pass
                time.sleep(0.25)
        return False

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)


def _server_already_healthy(host: str, port: int) -> bool:
    try:
        with httpx.Client(timeout=1.0) as client:
            r = client.get(f"http://{host}:{port}/api/health")
            return r.status_code == 200
    except Exception:
        return False


def run_desktop_app(
    *,
    host: str = "127.0.0.1",
    port: int = 8420,
    enable_watcher: bool = True,
    browser_only: bool = False,
) -> None:
    """Launch the FastAPI backend, system tray icon, and native desktop window."""
    url = f"http://{host}:{port}"
    owned_server: _BackgroundServer | None = None
    if not _server_already_healthy(host, port):
        owned_server = _BackgroundServer(host, port, enable_watcher=enable_watcher)
        owned_server.start()
        if not owned_server.wait_ready(timeout=25.0):
            owned_server.stop()
            raise RuntimeError(f"Local API server failed to start on {url}")

    import pystray

    quitting = threading.Event()
    window_ref: dict[str, Any] = {"window": None}

    def _open_ui(_icon: Any = None, _item: Any = None) -> None:
        win = window_ref["window"]
        if win is not None:
            try:
                win.show()
                win.restore()
                return
            except Exception:
                pass
        webbrowser.open(url)

    def _open_browser(_icon: Any = None, _item: Any = None) -> None:
        webbrowser.open(url)

    def _sync_watched(_icon: Any = None, _item: Any = None) -> None:
        def _worker() -> None:
            try:
                with httpx.Client(timeout=120.0) as client:
                    h = client.get(f"{url}/api/health").json()
                    ws = h.get("active_workspace", "default")
                    client.post(f"{url}/api/workspaces/{ws}/sync", json={})
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _quit(icon: Any, _item: Any = None) -> None:
        quitting.set()
        win = window_ref["window"]
        if win is not None:
            try:
                win.destroy()
            except Exception:
                pass
        icon.stop()

    tray = pystray.Icon(
        "Nullis",
        create_tray_image(),
        "Nullis",
        menu=pystray.Menu(
            pystray.MenuItem("Open Nullis", _open_ui, default=True),
            pystray.MenuItem("Sync Watched Folders", _sync_watched),
            pystray.MenuItem("Open in Browser", _open_browser),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", _quit),
        ),
    )
    tray.run_detached()

    try:
        if browser_only:
            webbrowser.open(url)
            while not quitting.is_set():
                quitting.wait(0.5)
        else:
            try:
                import webview

                win = webview.create_window(
                    "Nullis",
                    url,
                    width=1320,
                    height=860,
                    min_size=(960, 640),
                )
                window_ref["window"] = win

                def _on_closing() -> bool:
                    if quitting.is_set():
                        return True
                    try:
                        win.hide()
                    except Exception:
                        return True
                    return False

                win.events.closing += _on_closing
                webview.start()
            except Exception:
                window_ref["window"] = None
                webbrowser.open(url)
                while not quitting.is_set():
                    quitting.wait(0.5)
    except KeyboardInterrupt:
        quitting.set()
    finally:
        try:
            tray.stop()
        except Exception:
            pass
        if owned_server is not None:
            owned_server.stop()
