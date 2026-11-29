"""Additional Phase 7 agent tools: sandboxed Python runner and optional web search."""

from __future__ import annotations

import ast
import atexit
import html
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import unicodedata
from typing import Any

import httpx

ALLOWED_IMPORTS = {
    "math",
    "statistics",
    "json",
    "csv",
    "re",
    "datetime",
    "decimal",
    "fractions",
    "itertools",
    "collections",
    "numpy",
}

FORBIDDEN_CALLS = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
}

FORBIDDEN_ATTRS = {
    "tb_frame",
    "f_globals",
    "f_locals",
    "f_builtins",
    "f_back",
    "f_code",
    "gi_frame",
    "gi_code",
    "cr_frame",
    "cr_code",
    "ag_frame",
    "ag_code",
    "func_globals",
    "func_code",
    "co_consts",
    "format",
    "format_map",
    "mro",
    "subclasses",
}


def validate_python_ast(code: str) -> str:
    """Normalize NFKC homoglyphs and statically validate Python code before sandbox execution."""
    norm_code = unicodedata.normalize("NFKC", code or "")
    try:
        tree = ast.parse(norm_code)
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in Python code: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    raise ValueError(f"Import of '{alias.name}' is not allowed in sandbox.")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_IMPORTS:
                raise ValueError(f"Import from '{node.module}' is not allowed in sandbox.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise ValueError(f"Call to '{node.func.id}()' is not allowed in sandbox.")
        elif isinstance(node, ast.Attribute):
            attr_norm = unicodedata.normalize("NFKC", node.attr)
            if attr_norm.startswith("__") or attr_norm in FORBIDDEN_ATTRS:
                raise ValueError(f"Access to attribute '{node.attr}' is blocked.")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.Delete)):
            raise ValueError(f"Statement '{type(node).__name__}' is not allowed in sandbox.")
    return norm_code


_MONTY_UNSUPPORTED_IMPORTS = {
    "statistics",
    "json",
    "csv",
    "re",
    "datetime",
    "decimal",
    "fractions",
    "itertools",
    "collections",
    "numpy",
}
_MONTY_LOCK = threading.Lock()
_MONTY_POOL: Any | None = None
_MONTY_POOL_TIMEOUT: float | None = None


def _shutdown_monty_pool() -> None:
    global _MONTY_POOL, _MONTY_POOL_TIMEOUT
    if _MONTY_POOL is not None:
        try:
            _MONTY_POOL.__exit__(None, None, None)
        except Exception:
            pass
        _MONTY_POOL = None
        _MONTY_POOL_TIMEOUT = None


atexit.register(_shutdown_monty_pool)


def _needs_subprocess_modules(norm_code: str) -> bool:
    """Return True if snippet references numpy/stdlib modules needing isolated python -I."""
    tree = ast.parse(norm_code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _MONTY_UNSUPPORTED_IMPORTS:
                    return True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in _MONTY_UNSUPPORTED_IMPORTS:
                return True
        elif isinstance(node, ast.Name) and node.id in {"np", "numpy", "statistics", "math"}:
            # math is available in Monty too, but pre-imported np/statistics aliases need python -I
            if node.id != "math":
                return True
    return False


def _run_with_monty(norm_code: str, timeout_s: float) -> dict[str, Any] | None:
    """Execute pure-Python calculation in Pydantic Monty Rust sandbox; return None on fallback."""
    global _MONTY_POOL, _MONTY_POOL_TIMEOUT
    try:
        import pydantic_monty as pm
    except ImportError:
        return None

    req_timeout = float(timeout_s)
    with _MONTY_LOCK:
        try:
            if _MONTY_POOL is None or _MONTY_POOL_TIMEOUT != req_timeout:
                _shutdown_monty_pool()
                pool = pm.Monty(request_timeout=req_timeout)
                pool.__enter__()
                _MONTY_POOL = pool
                _MONTY_POOL_TIMEOUT = req_timeout
            col = pm.CollectString(max_bytes=4096)
            with _MONTY_POOL.checkout() as sess:
                result = sess.feed_run(norm_code, print_callback=col, skip_type_check=True)
            stdout = col.output.strip()
            if not stdout and result is not None:
                stdout = repr(result)
            return {
                "ok": True,
                "stdout": stdout[:4000],
                "stderr": "",
                "error": "",
                "sandbox": "monty",
            }
        except pm.MontySyntaxError:
            return None
        except pm.MontyError as exc:
            err_str = str(exc)
            # Fall back to isolated python -I only if Monty lacks a safe stdlib feature
            if "ModuleNotFoundError" in err_str or "NotImplemented" in err_str:
                return None
            if "timeout" in err_str.lower():
                _shutdown_monty_pool()
                err_str = f"Execution timed out after {req_timeout}s ({err_str})"
            return {
                "ok": False,
                "stdout": "",
                "stderr": err_str[:2000],
                "error": err_str[:2000],
                "sandbox": "monty",
            }
        except Exception:
            _shutdown_monty_pool()
            return None


def run_sandboxed_python(code: str, timeout_s: float = 4.0) -> dict[str, Any]:
    """Execute validated calculation/analysis Python via Pydantic Monty or isolated python -I."""
    try:
        norm_code = validate_python_ast(code)
    except ValueError as exc:
        return {"ok": False, "stdout": "", "stderr": "", "error": str(exc), "sandbox": "ast"}

    if not _needs_subprocess_modules(norm_code):
        monty_res = _run_with_monty(norm_code, timeout_s=timeout_s)
        if monty_res is not None:
            return monty_res

    code = norm_code

    wrapper = textwrap.dedent(
        """
        import math, statistics, json, csv, re, datetime, decimal, fractions, itertools, collections
        try:
            import numpy as np
        except Exception:
            np = None

        ALLOWED = {
            "math", "statistics", "json", "csv", "re", "datetime",
            "decimal", "fractions", "itertools", "collections", "numpy",
        }
        _real_import = __import__
        def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name.split(".")[0] not in ALLOWED:
                raise ImportError(f"Import of '{name}' is not allowed in sandbox.")
            return _real_import(name, globals, locals, fromlist, level)

        SAFE_BUILTINS = {
            "__import__": _safe_import,
            "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
            "enumerate": enumerate, "filter": filter, "float": float, "int": int,
            "len": len, "list": list, "map": map, "max": max, "min": min,
            "pow": pow, "print": print, "range": range, "reversed": reversed,
            "round": round, "set": set, "sorted": sorted, "str": str,
            "sum": sum, "tuple": tuple, "zip": zip,
        }
        ns = {
            "__builtins__": SAFE_BUILTINS,
            "math": math, "statistics": statistics, "json": json,
            "csv": csv, "re": re, "datetime": datetime,
            "decimal": decimal, "fractions": fractions,
            "itertools": itertools, "collections": collections,
            "np": np, "numpy": np,
        }
        exec(compile(USER_CODE, "<sandbox>", "exec"), ns, ns)
        """
    )
    script = f"USER_CODE = {code!r}\n" + wrapper

    allowed_env_keys = (
        ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT", "PATH")
        if os.name == "nt"
        else ("PATH", "LANG", "LC_ALL", "TMPDIR")
    )
    safe_env = {k: os.environ[k] for k in allowed_env_keys if k in os.environ}
    safe_env["PYTHONUTF8"] = "1"

    sub_kwargs: dict[str, Any] = {"env": safe_env}
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = subprocess.SW_HIDE
        sub_kwargs.update(
            {
                "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                "startupinfo": si,
            }
        )

    with tempfile.TemporaryDirectory() as empty_cwd:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                cwd=empty_cwd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                **sub_kwargs,
            )
            stdout = (proc.stdout or "")[:4000]
            stderr = (proc.stderr or "")[:2000]
            return {
                "ok": proc.returncode == 0,
                "stdout": stdout.strip(),
                "stderr": stderr.strip(),
                "error": stderr.strip() if proc.returncode != 0 else "",
                "sandbox": "subprocess",
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "stdout": "",
                "stderr": "",
                "error": f"Execution timed out after {timeout_s}s.",
            }
        except OSError as exc:
            return {"ok": False, "stdout": "", "stderr": "", "error": str(exc)}


_LINK_RE = re.compile(
    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>',
    re.IGNORECASE,
)
_SNIPPET_RE = re.compile(
    r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)</a>|<div[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)</div>',
    re.IGNORECASE,
)
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_html(fragment: str) -> str:
    return " ".join(html.unescape(_TAG_RE.sub(" ", fragment)).split())


def parse_duckduckgo_html(html_text: str, max_results: int = 5) -> list[dict[str, str]]:
    """Extract titles, URLs, and snippets from DuckDuckGo HTML search page."""
    links = _LINK_RE.findall(html_text)
    snippets = _SNIPPET_RE.findall(html_text)
    results: list[dict[str, str]] = []
    for idx, (href, raw_title) in enumerate(links[:max_results]):
        snip_raw = ""
        if idx < len(snippets):
            snip_raw = snippets[idx][0] or snippets[idx][1]
        results.append(
            {
                "title": _clean_html(raw_title),
                "url": html.unescape(href),
                "snippet": _clean_html(snip_raw),
            }
        )
    return results


def search_web(
    query: str,
    max_results: int = 5,
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, str]]:
    """Query DuckDuckGo HTML endpoint for optional web fallback."""
    with httpx.Client(
        timeout=12.0,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 Nullis/0.1"},
        transport=transport,
    ) as client:
        resp = client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
        )
        resp.raise_for_status()
        return parse_duckduckgo_html(resp.text, max_results=max_results)
