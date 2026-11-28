"""Additional Phase 7 agent tools: sandboxed Python runner and optional web search."""

from __future__ import annotations

import ast
import html
import re
import subprocess
import sys
import tempfile
import textwrap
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


def validate_python_ast(code: str) -> None:
    """Validate Python code statically before running in an isolated subprocess."""
    try:
        tree = ast.parse(code)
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
            if node.attr.startswith("__"):
                raise ValueError(f"Access to dunder attribute '{node.attr}' is blocked.")


def run_sandboxed_python(code: str, timeout_s: float = 4.0) -> dict[str, Any]:
    """Execute validated calculation/analysis Python in an isolated child process."""
    try:
        validate_python_ast(code)
    except ValueError as exc:
        return {"ok": False, "stdout": "", "stderr": "", "error": str(exc)}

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

    with tempfile.TemporaryDirectory() as empty_cwd:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                cwd=empty_cwd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            stdout = (proc.stdout or "")[:4000]
            stderr = (proc.stderr or "")[:2000]
            return {
                "ok": proc.returncode == 0,
                "stdout": stdout.strip(),
                "stderr": stderr.strip(),
                "error": stderr.strip() if proc.returncode != 0 else "",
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
