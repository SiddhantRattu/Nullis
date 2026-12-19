"""Module entrypoint for `python -m rag_agent` and frozen `Nullis.exe`."""

from __future__ import annotations

import multiprocessing
import sys
import threading
import time
import traceback
from pathlib import Path

from rag_agent.config import is_packaged_app, is_packaged_windows_app
from rag_agent.desktop import ensure_windowless_stdio, run_desktop_app


def _launch_desktop_with_optional_file(file_arg: Path | None = None) -> None:

    if file_arg is not None:

        def _ingest_after_boot() -> None:
            from rag_agent.win_integration import quick_add_path

            time.sleep(2.5)
            try:
                quick_add_path(file_arg)
            except Exception:
                traceback.print_exc()

        threading.Thread(
            target=_ingest_after_boot,
            name="nullis-open-file",
            daemon=True,
        ).start()
    run_desktop_app()


def main() -> None:
    multiprocessing.freeze_support()
    packaged = is_packaged_app() or is_packaged_windows_app()
    if packaged or sys.stdout is None or sys.stderr is None:
        ensure_windowless_stdio()
    try:
        if packaged and len(sys.argv) <= 1:
            _launch_desktop_with_optional_file()
            return
        if packaged and len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
            cand = Path(sys.argv[1])
            if cand.is_file():
                _launch_desktop_with_optional_file(cand)
                return

        from rag_agent.cli import app

        app()
    except Exception:
        if packaged:
            traceback.print_exc()
            try:
                sys.stderr.flush()
            except Exception:
                pass
        raise


if __name__ == "__main__":
    main()
