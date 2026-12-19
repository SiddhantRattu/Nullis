"""Additional Phase 7 agent tools: sandboxed Python runner and optional web search."""

from __future__ import annotations

import ast
import atexit
import difflib
import html
import ipaddress
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx

from rag_agent import __version__

_NULLIS_WEB_UA = f"Nullis/{__version__} (local desktop assistant; https://github.com/nullis-app)"

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}

_WX_HINT_RE = re.compile(
    r"\b(weather|temperature|temp|forecast|rain|raining|snow|snowing|humidity|wind|sunny|cloudy|hot|cold|warm|chilly|freezing|celsius|fahrenheit)\b",
    re.IGNORECASE,
)
_WX_NON_LOC_RE = re.compile(
    r"\b(cpu|gpu|vram|oven|cooking|meat|fever|body|color temperature|kelvin|water boiling)\b",
    re.IGNORECASE,
)
_WX_IN_LOC_RE = re.compile(
    r"\b(?:weather|temperature|temp|forecast|humidity|wind|rain)\s+(?:in|at|for|of)\s+([a-zA-ZÀ-ÿ][a-zA-ZÀ-ÿ\s,.-]{1,50})",
    re.IGNORECASE,
)
_WX_HOW_LOC_RE = re.compile(
    r"\bhow\s+(?:hot|cold|warm|chilly|sunny|rainy|windy)\s+(?:is\s+it|will\s+it\s+be)\s+(?:in|at)\s+([a-zA-ZÀ-ÿ][a-zA-ZÀ-ÿ\s,.-]{1,50})",
    re.IGNORECASE,
)
_WX_LEAD_LOC_RE = re.compile(
    r"^([a-zA-ZÀ-ÿ][a-zA-ZÀ-ÿ\s.-]{1,40}?)\s+(?:weather|temperature|forecast)\b",
    re.IGNORECASE,
)
_WX_TRAIL_NOISE_RE = re.compile(
    r"(?:\s+(?:i\s+want\b.*|for\s+(?:today|tomorrow|tonight|now|this\b).*|what\s+about\b.*|how\s+about\b.*|tell\s+me\b.*|today|tomorrow|tonight|right\s+now|now|currently|this\s+week|this\s+weekend|this\s+morning|this\s+evening|weather|temperature|forecast|please))+[\s?!.,]*$",
    re.IGNORECASE,
)
_WX_CANONICAL_WORDS = ("weather", "temperature", "forecast", "humidity")
_WX_FALSE_POSITIVES = {
    "whether",
    "leather",
    "feather",
    "heather",
    "feature",
    "literature",
    "signature",
    "miniature",
    "aperture",
    "departure",
    "rapture",
    "capture",
    "sculpture",
    "structure",
    "creature",
    "nature",
}
_WX_WORD_RE = re.compile(r"\b([a-zA-Z]{5,})\b")


def _normalize_weather_typos(query: str) -> str:
    """Normalize common weather-keyword typos while leaving unrelated English words intact."""

    def _repl(match: re.Match[str]) -> str:
        word = match.group(1)
        low = word.lower()
        if low in _WX_FALSE_POSITIVES or low in _WX_CANONICAL_WORDS:
            return word
        close = difflib.get_close_matches(low, _WX_CANONICAL_WORDS, n=1, cutoff=0.84)
        return close[0] if close else word

    return _WX_WORD_RE.sub(_repl, query or "")
_NEWS_HINT_RE = re.compile(
    r"\b(news|today|yesterday|this week|headline|latest|recent|202[4-9]|2030|breaking|update|released|announced)\b",
    re.IGNORECASE,
)
_ACADEMIC_HINT_RE = re.compile(
    r"\b(paper|study|research|arxiv|algorithm|benchmark|architecture|transformer|neural|clinical|quantum|theorem|dataset|survey|preprint|biology|physics)\b",
    re.IGNORECASE,
)
_GITHUB_HINT_RE = re.compile(
    r"\b(github|open source|open-source|library|framework|sdk|cli|repo|repository|package|plugin|python|rust|javascript|typescript|docker|llm|release|version|changelog)\b",
    re.IGNORECASE,
)
_COMMUNITY_HINT_RE = re.compile(
    r"\b(review|reviews|worth it|vs\b|versus|compare|comparison|alternative|alternatives|opinion|experience|recommend|best|pros|cons|pricing|cost)\b",
    re.IGNORECASE,
)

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
    "fromfile",
    "loadtxt",
    "savetxt",
    "tofile",
    "memmap",
    "load",
    "save",
    "savez",
    "savez_compressed",
    "genfromtxt",
    "ctypeslib",
    "f2py",
    "system",
    "popen",
    "Popen",
    "_sys",
    # Module/reflection escape primitives
    "sys",
    "modules",
    "builtins",
    "operator",
    "attrgetter",
    "itemgetter",
    "methodcaller",
    "types",
    "codecs",
    "os",
    "posix",
    "nt",
    "subprocess",
    "importlib",
    "inspect",
    "ctypes",
    "signal",
    "resource",
    "io",
    "pathlib",
    "shutil",
    "socket",
    "urllib",
    "http",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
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
                if "." in alias.name or alias.name not in ALLOWED_IMPORTS:
                    raise ValueError(f"Import of '{alias.name}' is not allowed in sandbox.")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0 or "." in mod or mod not in ALLOWED_IMPORTS:
                raise ValueError(f"Import from '{node.module}' is not allowed in sandbox.")
            for alias in node.names:
                attr_name = unicodedata.normalize("NFKC", alias.name)
                if (
                    attr_name == "*"
                    or attr_name.startswith("_")
                    or attr_name in FORBIDDEN_ATTRS
                    or attr_name in FORBIDDEN_CALLS
                ):
                    raise ValueError(f"Import of '{alias.name}' from '{mod}' is blocked.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise ValueError(f"Call to '{node.func.id}()' is not allowed in sandbox.")
            if (
                isinstance(node.func, ast.Attribute)
                and unicodedata.normalize("NFKC", node.func.attr) in FORBIDDEN_CALLS
            ):
                raise ValueError(f"Call to '.{node.func.attr}()' is not allowed in sandbox.")
        elif isinstance(node, ast.Attribute):
            attr_norm = unicodedata.normalize("NFKC", node.attr)
            if attr_norm.startswith("_") or attr_norm in FORBIDDEN_ATTRS:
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
        import math as _raw_math, statistics as _raw_statistics, json as _raw_json
        import csv as _raw_csv, re as _raw_re, datetime as _raw_datetime
        import decimal as _raw_decimal, fractions as _raw_fractions
        import itertools as _raw_itertools, collections as _raw_collections
        import types as _types

        def _facade(_mod, _names):
            return _types.SimpleNamespace(
                **{k: getattr(_mod, k) for k in _names if hasattr(_mod, k)}
            )

        math = _types.SimpleNamespace(
            **{
                k: v
                for k, v in vars(_raw_math).items()
                if not k.startswith("_") and not isinstance(v, _types.ModuleType)
            }
        )
        statistics = _facade(
            _raw_statistics,
            (
                "mean", "fmean", "geometric_mean", "harmonic_mean", "median",
                "median_low", "median_high", "median_grouped", "mode", "multimode",
                "pstdev", "pvariance", "stdev", "variance", "quantiles",
                "covariance", "correlation", "linear_regression", "NormalDist",
                "StatisticsError",
            ),
        )
        json = _facade(_raw_json, ("loads", "dumps", "JSONDecodeError"))
        csv = _facade(
            _raw_csv,
            (
                "reader", "writer", "DictReader", "DictWriter", "Sniffer",
                "QUOTE_ALL", "QUOTE_MINIMAL", "QUOTE_NONNUMERIC", "QUOTE_NONE", "Error",
            ),
        )
        re = _facade(
            _raw_re,
            (
                "compile", "match", "search", "fullmatch", "findall", "finditer",
                "sub", "subn", "split", "escape",
                "IGNORECASE", "MULTILINE", "DOTALL", "VERBOSE", "ASCII",
                "I", "M", "S", "X", "A", "error",
            ),
        )
        datetime = _facade(
            _raw_datetime,
            ("date", "time", "datetime", "timedelta", "timezone", "MINYEAR", "MAXYEAR"),
        )
        decimal = _facade(
            _raw_decimal,
            (
                "Decimal", "Context", "localcontext", "getcontext",
                "ROUND_HALF_UP", "ROUND_HALF_EVEN", "ROUND_DOWN", "ROUND_UP",
                "ROUND_CEILING", "ROUND_FLOOR", "InvalidOperation", "DivisionByZero",
            ),
        )
        fractions = _facade(_raw_fractions, ("Fraction",))
        itertools = _facade(
            _raw_itertools,
            (
                "accumulate", "chain", "combinations", "combinations_with_replacement",
                "compress", "count", "cycle", "dropwhile", "filterfalse", "groupby",
                "islice", "pairwise", "permutations", "product", "repeat", "starmap",
                "takewhile", "tee", "zip_longest",
            ),
        )
        collections = _facade(
            _raw_collections,
            ("Counter", "defaultdict", "deque", "namedtuple", "OrderedDict", "ChainMap"),
        )
        del _raw_math, _raw_statistics, _raw_json, _raw_csv, _raw_re
        del _raw_datetime, _raw_decimal, _raw_fractions, _raw_itertools, _raw_collections

        try:
            import numpy as _real_np
            _safe_linalg = _types.SimpleNamespace(
                norm=_real_np.linalg.norm,
                solve=_real_np.linalg.solve,
                det=_real_np.linalg.det,
                inv=_real_np.linalg.inv,
            )
            np = _types.SimpleNamespace(
                array=_real_np.array, asarray=_real_np.asarray, arange=_real_np.arange,
                linspace=_real_np.linspace, zeros=_real_np.zeros, ones=_real_np.ones,
                mean=_real_np.mean, median=_real_np.median, std=_real_np.std, var=_real_np.var,
                sum=_real_np.sum, min=_real_np.min, max=_real_np.max,
                percentile=_real_np.percentile, quantile=_real_np.quantile,
                corrcoef=_real_np.corrcoef, cov=_real_np.cov, dot=_real_np.dot, matmul=_real_np.matmul,
                sqrt=_real_np.sqrt, log=_real_np.log, log10=_real_np.log10, exp=_real_np.exp,
                abs=_real_np.abs, round=_real_np.round, clip=_real_np.clip, cumsum=_real_np.cumsum,
                diff=_real_np.diff, polyfit=_real_np.polyfit, polyval=_real_np.polyval,
                sort=_real_np.sort, argsort=_real_np.argsort, unique=_real_np.unique,
                where=_real_np.where, isnan=_real_np.isnan, isfinite=_real_np.isfinite,
                nanmean=_real_np.nanmean, nanmedian=_real_np.nanmedian, nansum=_real_np.nansum,
                linalg=_safe_linalg,
            )
            del _real_np, _safe_linalg
        except Exception:
            np = None

        try:
            import resource as _resource
            for _rname, _rval in (
                ("RLIMIT_AS", 1024 * 1024 * 1024),
                ("RLIMIT_FSIZE", 0),
                ("RLIMIT_CORE", 0),
                ("RLIMIT_CPU", max(2, int(SANDBOX_TIMEOUT_S) + 2)),
            ):
                _rconst = getattr(_resource, _rname, None)
                if _rconst is not None:
                    try:
                        _soft, _hard = _resource.getrlimit(_rconst)
                        _cap = _rval if _hard < 0 else min(_rval, _hard)
                        _resource.setrlimit(_rconst, (_cap, _cap))
                    except Exception:
                        pass
            del _resource
        except Exception:
            pass

        del _types, _facade

        SAFE_MODULES = {
            "math": math, "statistics": statistics, "json": json,
            "csv": csv, "re": re, "datetime": datetime,
            "decimal": decimal, "fractions": fractions,
            "itertools": itertools, "collections": collections,
            "numpy": np,
        }
        def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level != 0 or "." in name or name not in SAFE_MODULES:
                raise ImportError(f"Import of '{name}' is not allowed in sandbox.")
            mod = SAFE_MODULES[name]
            if mod is None:
                raise ImportError(f"{name} is unavailable in sandbox.")
            for attr in (fromlist or ()):
                if attr == "*" or str(attr).startswith("_") or not hasattr(mod, attr):
                    raise ImportError(f"Import of '{attr}' from '{name}' is blocked.")
            return mod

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
    script = f"USER_CODE = {code!r}\nSANDBOX_TIMEOUT_S = {float(timeout_s)!r}\n" + wrapper

    allowed_env_keys = (
        ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT", "PATH")
        if os.name == "nt"
        else ("PATH", "LANG", "LC_ALL", "TMPDIR")
    )
    safe_env = {k: os.environ[k] for k in allowed_env_keys if k in os.environ}
    safe_env["PYTHONUTF8"] = "1"
    safe_env["OPENBLAS_NUM_THREADS"] = "1"
    safe_env["OMP_NUM_THREADS"] = "1"
    safe_env["MKL_NUM_THREADS"] = "1"
    safe_env["NUMEXPR_NUM_THREADS"] = "1"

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

    if getattr(sys, "frozen", False):
        py_exe = None
        for cand_name in ("python", "python3"):
            for entry in os.environ.get("PATH", "").split(os.pathsep):
                if not entry:
                    continue
                if os.name == "nt" and "windowsapps" in entry.lower():
                    continue
                found = shutil.which(cand_name, path=entry)
                if found:
                    py_exe = found
                    break
            if py_exe:
                break
        if not py_exe:
            return {
                "ok": False,
                "stdout": "",
                "stderr": "",
                "error": (
                    "Extended Python execution requires Python installed on PATH "
                    "when running in standalone MSIX/EXE mode."
                ),
            }
    else:
        py_exe = sys.executable

    with tempfile.TemporaryDirectory() as empty_cwd:
        try:
            proc = subprocess.run(
                [py_exe, "-I", "-c", script],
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
_ANCHOR_ATTR_RE = re.compile(r"<a\b([^>]*)>([\s\S]*?)</a>", re.IGNORECASE)
_HREF_ATTR_RE = re.compile(r'href=["\']([^"\']+)["\']', re.IGNORECASE)
_RESULT_LINK_CLS_RE = re.compile(r'class=["\'][^"\']*result-link[^"\']*["\']', re.IGNORECASE)
_LITE_SNIPPET_RE = re.compile(
    r'<td[^>]*class=["\'][^"\']*result-snippet[^"\']*["\'][^>]*>([\s\S]*?)</td>|<span[^>]*class=["\'][^"\']*result-snippet[^"\']*["\'][^>]*>([\s\S]*?)</span>',
    re.IGNORECASE,
)
_STRIP_BLOCKS_RE = re.compile(
    r"<(script|style|noscript|svg|nav|footer|header|aside|form)\b[^>]*>[\s\S]*?</\1>",
    re.IGNORECASE,
)
_MAIN_CONTENT_RE = re.compile(
    r"<(?:article|main)\b[^>]*>([\s\S]*?)</(?:article|main)>",
    re.IGNORECASE,
)
_TABLE_RE = re.compile(r"<table\b[^>]*>[\s\S]*?</table>", re.IGNORECASE)
_TR_RE = re.compile(r"<tr\b[^>]*>([\s\S]*?)</tr>", re.IGNORECASE)
_CELL_RE = re.compile(r"<t[hd]\b[^>]*>([\s\S]*?)</t[hd]>", re.IGNORECASE)
_META_TAG_RE = re.compile(r"<meta\b([^>]*)>", re.IGNORECASE)
_META_KEY_RE = re.compile(r'(?:property|name)\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
_META_CONTENT_RE = re.compile(r'content\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
_TIME_DATETIME_RE = re.compile(r'<time\b[^>]*datetime\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
_JSONLD_DATE_RE = re.compile(r'"date(?:Published|Modified)"\s*:\s*"([^"]+)"', re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"(?<![0-9])((?:199\d|20[0-3]\d)-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01]))(?![0-9])")
_BLOCK_BREAK_RE = re.compile(r"</(?:p|div|h[1-6]|li|blockquote)>|<br\s*/?>", re.IGNORECASE)


def _normalize_date_str(raw: str) -> str:
    """Normalize an ISO or RFC-2822 timestamp string to YYYY-MM-DD, or '' if invalid."""
    txt = html.unescape(str(raw or "")).strip()
    if not txt:
        return ""
    m = _ISO_DATE_RE.search(txt)
    if m:
        try:
            d = date.fromisoformat(m.group(1))
            if 1995 <= d.year <= 2035:
                return d.isoformat()
        except ValueError:
            pass
    try:
        dt = parsedate_to_datetime(txt)
        if 1995 <= dt.year <= 2035:
            return dt.strftime("%Y-%m-%d")
    except Exception:
        pass
    return ""


def extract_html_published_date(raw_html: str) -> str:
    """Extract publication or update date (YYYY-MM-DD) from HTML meta tags, JSON-LD, or <time>."""
    if not raw_html:
        return ""
    head_slice = raw_html[:65536]
    pub_keys = {
        "article:published_time",
        "og:published_time",
        "pubdate",
        "publishdate",
        "dc.date",
        "dc.date.issued",
        "date",
    }
    mod_keys = {"article:modified_time", "og:updated_time"}
    mod_fallback = ""
    for attrs in _META_TAG_RE.findall(head_slice):
        k_m = _META_KEY_RE.search(attrs)
        c_m = _META_CONTENT_RE.search(attrs)
        if not k_m or not c_m:
            continue
        key = k_m.group(1).strip().lower()
        norm = _normalize_date_str(c_m.group(1))
        if not norm:
            continue
        if key in pub_keys:
            return norm
        if key in mod_keys and not mod_fallback:
            mod_fallback = norm
    for m in _JSONLD_DATE_RE.finditer(raw_html[:131072]):
        norm = _normalize_date_str(m.group(1))
        if norm:
            return norm
    if mod_fallback:
        return mod_fallback
    for m in _TIME_DATETIME_RE.finditer(raw_html[:131072]):
        norm = _normalize_date_str(m.group(1))
        if norm:
            return norm
    return ""


def _html_table_to_markdown(table_html: str) -> str:
    """Convert a simple HTML data table into compact Markdown table lines."""
    rows: list[list[str]] = []
    for tr_inner in _TR_RE.findall(table_html):
        cells = [_clean_html(c).replace("|", r"\|")[:80] for c in _CELL_RE.findall(tr_inner)]
        if cells and any(cells):
            rows.append(cells)
        if len(rows) >= 15:
            break
    if len(rows) < 2:
        return ""
    col_count = len(rows[0])
    if col_count < 2 or col_count > 10:
        return ""
    norm_rows: list[list[str]] = []
    for r in rows:
        padded = (r + [""] * col_count)[:col_count]
        norm_rows.append(padded)
    header = "| " + " | ".join(norm_rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
    return "\n".join([header, sep, *body])


def _clean_html_with_breaks(fragment: str) -> str:
    with_breaks = _BLOCK_BREAK_RE.sub("\n", fragment)
    stripped = html.unescape(_TAG_RE.sub(" ", with_breaks))
    lines = [" ".join(line.split()) for line in stripped.splitlines()]
    out_lines: list[str] = []
    prev_blank = False
    for ln in lines:
        if not ln:
            if not prev_blank and out_lines:
                out_lines.append("")
            prev_blank = True
        else:
            out_lines.append(ln)
            prev_blank = False
    return "\n".join(out_lines).strip()


def _extract_structured_html(raw_html: str) -> tuple[str, str]:
    """Extract readable text preserving data tables as Markdown plus publication date."""
    published_at = extract_html_published_date(raw_html)
    cleaned = _STRIP_BLOCKS_RE.sub(" ", raw_html)
    main_candidates = _MAIN_CONTENT_RE.findall(cleaned)
    chosen = max(main_candidates, key=lambda m: len(_clean_html(m)), default="")
    target_html = chosen if len(_clean_html(chosen)) >= 220 else cleaned

    tables: list[str] = []

    def _tbl_repl(match: re.Match[str]) -> str:
        md = _html_table_to_markdown(match.group(0))
        if not md:
            return " "
        tok = f"__NULLIS_TBL_{len(tables)}__"
        tables.append(md)
        return f"\n\n{tok}\n\n"

    tokenized = _TABLE_RE.sub(_tbl_repl, target_html)
    text = _clean_html_with_breaks(tokenized)
    for idx, md in enumerate(tables):
        text = text.replace(f"__NULLIS_TBL_{idx}__", f"\n\n{md}\n\n")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, published_at


def _clean_html(fragment: str) -> str:
    return " ".join(html.unescape(_TAG_RE.sub(" ", fragment)).split())


def _unwrap_ddg_url(href: str) -> str:
    raw = html.unescape((href or "").strip())
    if not raw:
        return ""
    if raw.startswith("//"):
        raw = f"https:{raw}"
    elif raw.startswith("/l/?"):
        raw = f"https://duckduckgo.com{raw}"
    parsed = urlparse(raw)
    if "duckduckgo.com" in (parsed.netloc or "").lower() and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            raw = unquote(uddg[0]).strip()
            parsed = urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return ""
    return raw


def _domain_from_url(url: str) -> str:
    netloc = (urlparse(url).netloc or "").lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    return netloc


def parse_duckduckgo_html(html_text: str, max_results: int = 5) -> list[dict[str, str]]:
    """Extract titles, unwrapped URLs, domains, and snippets from DuckDuckGo HTML search page."""
    links = _LINK_RE.findall(html_text)
    snippets = _SNIPPET_RE.findall(html_text)
    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for idx, (href, raw_title) in enumerate(links):
        if len(results) >= max_results:
            break
        url = _unwrap_ddg_url(href)
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        snip_raw = ""
        if idx < len(snippets):
            snip_raw = snippets[idx][0] or snippets[idx][1]
        results.append(
            {
                "title": _clean_html(raw_title),
                "url": url,
                "domain": _domain_from_url(url),
                "snippet": _clean_html(snip_raw),
            }
        )
    return results


def parse_duckduckgo_lite_html(html_text: str, max_results: int = 5) -> list[dict[str, str]]:
    """Extract titles, unwrapped URLs, domains, and snippets from DuckDuckGo Lite HTML."""
    links: list[tuple[str, str]] = []
    for attrs, inner in _ANCHOR_ATTR_RE.findall(html_text):
        if not _RESULT_LINK_CLS_RE.search(attrs):
            continue
        href_m = _HREF_ATTR_RE.search(attrs)
        if href_m:
            links.append((href_m.group(1), inner))
    snippets = _LITE_SNIPPET_RE.findall(html_text)
    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for idx, (href, raw_title) in enumerate(links):
        if len(results) >= max_results:
            break
        url = _unwrap_ddg_url(href)
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        snip_raw = ""
        if idx < len(snippets):
            snip_raw = snippets[idx][0] or snippets[idx][1]
        results.append(
            {
                "title": _clean_html(raw_title),
                "url": url,
                "domain": _domain_from_url(url),
                "snippet": _clean_html(snip_raw),
            }
        )
    return results


def parse_rss_xml(xml_text: str, max_results: int = 5) -> list[dict[str, str]]:
    """Safely parse RSS 2.0 XML search/news items into normalized web search hits."""
    raw_xml = (xml_text or "").strip()
    if not raw_xml:
        return []
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError:
        return []
    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in root.findall(".//item"):
        if len(results) >= max_results:
            break
        title = _clean_html(item.findtext("title") or "")
        link = html.unescape((item.findtext("link") or "").strip())
        parsed = urlparse(link)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            continue
        if "bing.com/news/apiclick.aspx" in link.lower():
            qs = parse_qs(parsed.query)
            raw_u = qs.get("url")
            if raw_u and raw_u[0].startswith(("http://", "https://")):
                link = unquote(raw_u[0]).strip()
                parsed = urlparse(link)
        if link in seen_urls:
            continue
        seen_urls.add(link)
        desc = _clean_html(item.findtext("description") or "")
        pub_date = _clean_html(item.findtext("pubDate") or "")
        snippet = f"{desc} ({pub_date})".strip() if (desc and pub_date) else (desc or pub_date or title)
        norm_pub = _normalize_date_str(pub_date)
        row: dict[str, str] = {
            "title": title or _domain_from_url(link),
            "url": link,
            "domain": _domain_from_url(link),
            "snippet": snippet,
        }
        if norm_pub:
            row["published_at"] = norm_pub
        results.append(row)
    return results


def _extract_weather_location(query: str) -> str | None:
    q = _normalize_weather_typos((query or "").strip())
    if not q or not _WX_HINT_RE.search(q) or _WX_NON_LOC_RE.search(q):
        return None
    raw_loc = ""
    for pat in (_WX_IN_LOC_RE, _WX_HOW_LOC_RE, _WX_LEAD_LOC_RE):
        m = pat.search(q)
        if m:
            raw_loc = m.group(1)
            break
    if not raw_loc:
        return None
    loc = _WX_TRAIL_NOISE_RE.sub("", raw_loc).strip(" ?!.,")
    loc = re.sub(r"^(?:the|in|at|for|city of)\s+", "", loc, flags=re.IGNORECASE).strip(" ?!.,")
    if len(loc) < 2:
        return None
    return loc


def _search_open_meteo_weather(client: httpx.Client, query: str) -> list[dict[str, str]]:
    """Fetch live weather and temperature from Open-Meteo API for location weather queries."""
    loc = _extract_weather_location(query)
    if not loc:
        return []
    try:
        candidates = [loc]
        words = loc.split()
        if len(words) > 2:
            candidates.append(" ".join(words[:2]))
        if len(words) > 1:
            candidates.append(words[0])
        seen_cand: set[str] = set()
        geo_results: list[dict[str, Any]] = []
        for cand in candidates:
            c_low = cand.lower()
            if c_low in seen_cand or len(cand) < 2:
                continue
            seen_cand.add(c_low)
            geo = client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": cand, "count": 1, "language": "en", "format": "json"},
            )
            if geo.status_code != 200:
                continue
            geo_results = (geo.json() or {}).get("results") or []
            if geo_results:
                break
        if not geo_results:
            return []
        place = geo_results[0]
        lat = place.get("latitude")
        lon = place.get("longitude")
        if lat is None or lon is None:
            return []
        city = str(place.get("name") or loc).strip()
        country = str(place.get("country") or "").strip()
        full_name = f"{city}, {country}" if country else city

        wx = client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": 2,
            },
        )
        if wx.status_code != 200:
            return []
        data = wx.json() or {}
        cur = data.get("current") or {}
        temp_c = cur.get("temperature_2m")
        if temp_c is None:
            return []
        temp_c_f = float(temp_c)
        temp_f = (temp_c_f * 9.0 / 5.0) + 32.0
        feels_c = cur.get("apparent_temperature")
        feels_str = ""
        if feels_c is not None:
            feels_f = (float(feels_c) * 9.0 / 5.0) + 32.0
            feels_str = f" (feels like {float(feels_c):.1f}°C / {feels_f:.1f}°F)"
        code = int(cur.get("weather_code", -1)) if cur.get("weather_code") is not None else -1
        cond = _WMO_WEATHER_CODES.get(code, f"WMO code {code}" if code >= 0 else "Live reading")
        hum = cur.get("relative_humidity_2m")
        wind = cur.get("wind_speed_10m")
        obs_time = str(cur.get("time") or "").replace("T", " ")
        tz_abbr = str(data.get("timezone_abbreviation") or data.get("timezone") or "").strip()

        daily = data.get("daily") or {}
        hi_arr = daily.get("temperature_2m_max") or []
        lo_arr = daily.get("temperature_2m_min") or []
        precip_arr = daily.get("precipitation_probability_max") or []
        daily_parts: list[str] = []
        if hi_arr and lo_arr:
            daily_parts.append(f"Today's range: {lo_arr[0]}°C to {hi_arr[0]}°C")
        if precip_arr:
            daily_parts.append(f"Precipitation probability: {precip_arr[0]}%")
        if len(hi_arr) > 1 and len(lo_arr) > 1:
            daily_parts.append(f"Tomorrow: {lo_arr[1]}°C to {hi_arr[1]}°C")

        snippet_parts = [
            f"Current temperature in {full_name}: {temp_c_f:.1f}°C ({temp_f:.1f}°F){feels_str}.",
            f"Conditions: {cond}.",
        ]
        if hum is not None:
            snippet_parts.append(f"Humidity: {hum}%.")
        if wind is not None:
            snippet_parts.append(f"Wind: {wind} km/h.")
        if daily_parts:
            snippet_parts.append(" ".join(daily_parts) + ".")
        if obs_time:
            snippet_parts.append(f"Observed at {obs_time} {tz_abbr}.".strip())

        wx_hit: dict[str, str] = {
            "title": f"Open-Meteo Live Weather: {full_name}",
            "url": f"https://open-meteo.com/en/docs#latitude={lat}&longitude={lon}",
            "domain": "open-meteo.com",
            "snippet": " ".join(snippet_parts),
            "skip_enrich": "1",
        }
        norm_obs = _normalize_date_str(obs_time)
        if norm_obs:
            wx_hit["published_at"] = norm_obs
        return [wx_hit]
    except Exception:
        return []


def _search_bing_news_rss(client: httpx.Client, query: str, max_results: int) -> list[dict[str, str]]:
    """Query public Bing News RSS feed for relevant current articles & reviews."""
    try:
        resp = client.get(
            "https://www.bing.com/news/search",
            params={"q": query, "format": "rss"},
        )
        if resp.status_code != 200:
            return []
        return parse_rss_xml(resp.text, max_results=max_results)
    except Exception:
        return []


def _search_google_news_rss(client: httpx.Client, query: str, max_results: int) -> list[dict[str, str]]:
    """Query public Google News RSS feed for fresh news/current events."""
    try:
        resp = client.get(
            "https://news.google.com/rss/search",
            params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
        )
        if resp.status_code != 200:
            return []
        hits = parse_rss_xml(resp.text, max_results=max_results)
        for h in hits:
            h["skip_enrich"] = "1"
        return hits
    except Exception:
        return []


def _search_ddg_instant_answer(client: httpx.Client, query: str, max_results: int) -> list[dict[str, str]]:
    """Query DuckDuckGo Instant Answer JSON API."""
    try:
        resp = client.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
        )
        if resp.status_code != 200:
            return []
        data = resp.json() or {}
        out: list[dict[str, str]] = []
        abs_text = _clean_html(str(data.get("AbstractText") or ""))
        abs_url = str(data.get("AbstractURL") or "").strip()
        heading = _clean_html(str(data.get("Heading") or query))
        if abs_text and abs_url.startswith(("http://", "https://")):
            out.append(
                {
                    "title": heading,
                    "url": abs_url,
                    "domain": _domain_from_url(abs_url),
                    "snippet": abs_text,
                    "skip_enrich": "1",
                }
            )
        for topic in data.get("RelatedTopics") or []:
            if len(out) >= max_results:
                break
            if isinstance(topic, dict) and topic.get("FirstURL") and topic.get("Text"):
                t_url = str(topic["FirstURL"]).strip()
                if t_url.startswith(("http://", "https://")):
                    txt = _clean_html(str(topic["Text"]))
                    out.append(
                        {
                            "title": txt[:70] + ("..." if len(txt) > 70 else ""),
                            "url": t_url,
                            "domain": _domain_from_url(t_url),
                            "snippet": txt,
                            "skip_enrich": "1",
                        }
                    )
        return out[:max_results]
    except Exception:
        return []


def _search_wikipedia_api(
    client: httpx.Client, query: str, max_results: int
) -> list[dict[str, str]]:
    """Resilient fallback against English Wikipedia opensearch/query API."""
    clean_q = re.sub(
        r"^(?:what\s+is|what's|whats|who\s+is|tell\s+me\s+about|explain)\s+",
        "",
        (query or "").strip(),
        flags=re.IGNORECASE,
    ).strip(" ?!.") or query
    try:
        resp = client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": clean_q,
                "format": "json",
                "srlimit": max(1, min(max_results, 8)),
            },
        )
        if resp.status_code != 200:
            return []
        data = resp.json()
        items = ((data.get("query") or {}).get("search") or [])[:max_results]
        out: list[dict[str, str]] = []
        for item in items:
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            slug = title.replace(" ", "_")
            url = f"https://en.wikipedia.org/wiki/{slug}"
            out.append(
                {
                    "title": title,
                    "url": url,
                    "domain": "en.wikipedia.org",
                    "snippet": _clean_html(str(item.get("snippet") or "")),
                    "skip_enrich": "1",
                }
            )
        if out:
            top_titles = [h["title"] for h in out[:2]]
            try:
                ext_resp = client.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "prop": "extracts",
                        "exintro": 1,
                        "explaintext": 1,
                        "exchars": 1400,
                        "titles": "|".join(top_titles),
                        "format": "json",
                    },
                )
                if ext_resp.status_code == 200:
                    pages = ((ext_resp.json().get("query") or {}).get("pages") or {}).values()
                    extracts_by_title = {
                        str(p.get("title") or "").strip().lower(): " ".join(
                            str(p.get("extract") or "").split()
                        )
                        for p in pages
                        if isinstance(p, dict) and p.get("extract")
                    }
                    for h in out[:2]:
                        ext = extracts_by_title.get(h["title"].lower(), "")
                        if ext:
                            h["excerpt"] = ext
                            if len(ext) > len(h["snippet"]):
                                h["snippet"] = ext[:260].rstrip() + ("..." if len(ext) > 260 else "")
            except Exception:
                pass
        return out
    except Exception:
        return []


def search_web(
    query: str,
    max_results: int = 5,
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, str]]:
    """Search live web via sanctioned public APIs & RSS feeds (with mock-transport DDG support)."""
    q = (query or "").strip()
    if not q:
        return []
    cap = max(1, min(int(max_results or 5), 10))
    headers = {
        "User-Agent": _NULLIS_WEB_UA,
        "Accept-Language": "en-US,en;q=0.9",
    }
    with httpx.Client(
        timeout=12.0,
        follow_redirects=True,
        headers=headers,
        transport=transport,
    ) as client:
        if transport is not None:
            resp = client.post("https://html.duckduckgo.com/html/", data={"q": q})
            resp.raise_for_status()
            return parse_duckduckgo_html(resp.text, max_results=cap)

        results: list[dict[str, str]] = []
        seen_urls: set[str] = set()

        def _merge(items: list[dict[str, str]], *, limit: int = cap) -> None:
            added = 0
            for item in items:
                if len(results) >= cap or added >= limit:
                    break
                u = item.get("url") or ""
                if not u or u in seen_urls:
                    continue
                seen_urls.add(u)
                results.append(item)
                added += 1

        wx_hits = _search_open_meteo_weather(client, q)
        if wx_hits:
            _merge(wx_hits)
            return results[:cap]

        is_news = bool(_NEWS_HINT_RE.search(q))
        gnews_cache: list[dict[str, str]] | None = None

        def _get_gnews() -> list[dict[str, str]]:
            nonlocal gnews_cache
            if gnews_cache is None:
                gnews_cache = _search_google_news_rss(client, q, cap)
            return gnews_cache

        bing_limit = max(2, cap - 3)
        _merge(_search_bing_news_rss(client, q, max(3, cap)), limit=bing_limit)
        if is_news and len(results) < cap:
            _merge(_get_gnews(), limit=2)
        if len(results) < cap:
            _merge(_search_ddg_instant_answer(client, q, 2), limit=1 if is_news else 2)
        if len(results) < cap:
            _merge(_search_wikipedia_api(client, q, 2), limit=1 if is_news else 2)
        if len(results) < cap:
            _merge(_get_gnews(), limit=cap - len(results))

        return results[:cap]


def _search_hn_algolia(
    client: httpx.Client, query: str, max_results: int = 3
) -> list[dict[str, str]]:
    """Query Hacker News Algolia API for real community discussions and reviews."""
    cap = max(1, min(int(max_results or 3), 8))
    try:
        resp = client.get(
            "https://hn.algolia.com/api/v1/search",
            params={"query": query, "tags": "story", "hitsPerPage": cap},
        )
        if resp.status_code != 200:
            return []
        hits = (resp.json() or {}).get("hits") or []
        out: list[dict[str, str]] = []
        for item in hits[:cap]:
            if not isinstance(item, dict):
                continue
            title = _clean_html(str(item.get("title") or "")).strip()
            oid = str(item.get("objectID") or "").strip()
            raw_url = str(item.get("url") or "").strip()
            url = (
                raw_url
                if raw_url.startswith(("http://", "https://"))
                else (f"https://news.ycombinator.com/item?id={oid}" if oid else "")
            )
            if not title or not url:
                continue
            points = item.get("points")
            comments = item.get("num_comments")
            date_str = str(item.get("created_at") or "")[:10]
            story_txt = _clean_html(str(item.get("story_text") or ""))
            parts = []
            if date_str:
                parts.append(date_str)
            if points is not None:
                parts.append(f"{points} pts")
            if comments is not None:
                parts.append(f"{comments} comments")
            meta = f"HN ({', '.join(parts)})" if parts else "Hacker News discussion"
            snippet = f"{meta}: {story_txt[:220]}" if story_txt else f"{meta} — {title}"
            row: dict[str, str] = {
                "title": title,
                "url": url,
                "domain": _domain_from_url(url),
                "snippet": snippet,
            }
            if row["domain"] == "news.ycombinator.com":
                row["skip_enrich"] = "1"
            norm_date = _normalize_date_str(date_str)
            if norm_date:
                row["published_at"] = norm_date
            out.append(row)
        return out
    except Exception:
        return []


def _search_arxiv_api(
    client: httpx.Client, query: str, max_results: int = 3
) -> list[dict[str, str]]:
    """Query arXiv Atom API for scientific papers and preprints."""
    cap = max(1, min(int(max_results or 3), 8))
    try:
        resp = client.get(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": cap,
                "sortBy": "relevance",
            },
        )
        if resp.status_code != 200 or not resp.text.strip():
            return []
        root = ET.fromstring(resp.text)
        ns = "{http://www.w3.org/2005/Atom}"
        entries = root.findall(f".//{ns}entry") or root.findall(".//entry")
        out: list[dict[str, str]] = []
        for entry in entries[:cap]:
            t_el = entry.find(f"{ns}title")
            if t_el is None:
                t_el = entry.find("title")
            u_el = entry.find(f"{ns}id")
            if u_el is None:
                u_el = entry.find("id")
            s_el = entry.find(f"{ns}summary")
            if s_el is None:
                s_el = entry.find("summary")
            p_el = entry.find(f"{ns}published")
            if p_el is None:
                p_el = entry.find("published")

            title = _clean_html(t_el.text or "") if t_el is not None else ""
            url = (u_el.text or "").strip() if u_el is not None else ""
            if not title or not url.startswith(("http://", "https://")):
                continue
            summary = _clean_html(s_el.text or "") if s_el is not None else ""
            pub = str(p_el.text or "")[:10] if p_el is not None else ""
            author_els = entry.findall(f"{ns}author") or entry.findall("author")
            authors: list[str] = []
            for a in author_els[:3]:
                n_el = a.find(f"{ns}name")
                if n_el is None:
                    n_el = a.find("name")
                if n_el is not None and (n_el.text or "").strip():
                    authors.append(n_el.text.strip())
            hdr_bits = [b for b in [pub, ", ".join(authors)] if b]
            hdr = f"arXiv ({' · '.join(hdr_bits)}): " if hdr_bits else "arXiv: "
            ax_row: dict[str, str] = {
                "title": title,
                "url": url,
                "domain": "arxiv.org",
                "snippet": f"{hdr}{summary[:220]}".strip(),
                "excerpt": f"{hdr}{summary[:1400]}".strip(),
                "skip_enrich": "1",
            }
            norm_pub = _normalize_date_str(pub)
            if norm_pub:
                ax_row["published_at"] = norm_pub
            out.append(ax_row)
        return out
    except Exception:
        return []


def _search_github_repos(
    client: httpx.Client, query: str, max_results: int = 3
) -> list[dict[str, str]]:
    """Query GitHub public search API for repositories, libraries, and open-source tools."""
    cap = max(1, min(int(max_results or 3), 8))
    try:
        resp = client.get(
            "https://api.github.com/search/repositories",
            params={"q": query, "sort": "stars", "order": "desc", "per_page": cap},
            headers={"Accept": "application/vnd.github+json"},
        )
        if resp.status_code != 200:
            return []
        items = (resp.json() or {}).get("items") or []
        out: list[dict[str, str]] = []
        for repo in items[:cap]:
            if not isinstance(repo, dict):
                continue
            name = str(repo.get("full_name") or "").strip()
            url = str(repo.get("html_url") or "").strip()
            if not name or not url.startswith(("http://", "https://")):
                continue
            desc = _clean_html(str(repo.get("description") or "")).strip()
            stars = repo.get("stargazers_count")
            lang = str(repo.get("language") or "").strip()
            updated = str(repo.get("updated_at") or "")[:10]
            topics = [str(t).strip() for t in (repo.get("topics") or [])[:5] if str(t).strip()]
            meta_parts = []
            if stars is not None:
                meta_parts.append(f"{stars} stars")
            if lang:
                meta_parts.append(lang)
            if updated:
                meta_parts.append(f"updated {updated}")
            meta = f"GitHub ({', '.join(meta_parts)})" if meta_parts else "GitHub repository"
            topic_str = f" Topics: {', '.join(topics)}." if topics else ""
            snippet = f"{meta}: {desc}" if desc else meta
            excerpt = f"{meta}. {desc}{topic_str}".strip()
            gh_row: dict[str, str] = {
                "title": name,
                "url": url,
                "domain": "github.com",
                "snippet": snippet[:280],
                "excerpt": excerpt[:1200],
                "skip_enrich": "1",
            }
            norm_upd = _normalize_date_str(updated)
            if norm_upd:
                gh_row["published_at"] = norm_upd
            out.append(gh_row)
        return out
    except Exception:
        return []


def search_research_web(
    query: str,
    max_results: int = 6,
    *,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, str]]:
    """Intent-aware research web search combining HN, arXiv, GitHub, and general search_web."""
    q = (query or "").strip()
    if not q:
        return []
    cap = max(1, min(int(max_results or 6), 10))
    headers = {
        "User-Agent": _NULLIS_WEB_UA,
        "Accept-Language": "en-US,en;q=0.9",
    }
    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    def _merge(items: list[dict[str, str]], *, limit: int = cap) -> None:
        added = 0
        for item in items:
            if len(results) >= cap or added >= limit:
                break
            u = item.get("url") or ""
            if not u or u in seen_urls:
                continue
            seen_urls.add(u)
            results.append(item)
            added += 1

    with httpx.Client(
        timeout=12.0,
        follow_redirects=True,
        headers=headers,
        transport=transport,
    ) as client:
        wx_hits = _search_open_meteo_weather(client, q)
        if wx_hits:
            _merge(wx_hits)
            return results[:cap]

        is_acad = bool(_ACADEMIC_HINT_RE.search(q))
        is_gh = bool(_GITHUB_HINT_RE.search(q))
        is_comm = bool(_COMMUNITY_HINT_RE.search(q)) or is_gh

        if transport is not None:
            if is_acad and len(results) < cap:
                _merge(_search_arxiv_api(client, q, 2), limit=2)
            if is_gh and len(results) < cap:
                _merge(_search_github_repos(client, q, 2), limit=2)
            if is_comm and len(results) < cap:
                _merge(_search_hn_algolia(client, q, 2), limit=2)
            if len(results) < cap:
                _merge(search_web(q, max_results=cap, transport=transport), limit=cap - len(results))
            return results[:cap]

    def _run_conn(kind: str) -> tuple[str, list[dict[str, str]]]:
        if kind == "web":
            return kind, search_web(q, max_results=cap)
        with httpx.Client(timeout=12.0, follow_redirects=True, headers=headers) as c_local:
            if kind == "arxiv":
                return kind, _search_arxiv_api(c_local, q, 2)
            if kind == "github":
                return kind, _search_github_repos(c_local, q, 2)
            if kind == "hn":
                return kind, _search_hn_algolia(c_local, q, 2)
        return kind, []

    order: list[str] = []
    if is_acad:
        order.append("arxiv")
    if is_gh:
        order.append("github")
    if is_comm:
        order.append("hn")
    order.append("web")

    buckets: dict[str, list[dict[str, str]]] = {}
    if len(order) == 1:
        k, hits_k = _run_conn(order[0])
        buckets[k] = hits_k
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(order))) as pool:
            for k, hits_k in pool.map(_run_conn, order):
                buckets[k] = hits_k

    for k in order:
        if len(results) >= cap:
            break
        lim = cap - len(results) if k == "web" else 2
        _merge(buckets.get(k) or [], limit=lim)

    return results[:cap]


def _is_safe_public_url(url: str) -> bool:
    parsed = urlparse((url or "").strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return False
    if parsed.username or parsed.password:
        return False
    host = parsed.hostname.strip().lower().rstrip(".")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return False
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except OSError:
        try:
            ip = ipaddress.ip_address(host)
            return bool(ip.is_global)
        except ValueError:
            return False
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        addr_str = str(sockaddr[0]).split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(addr_str)
        except ValueError:
            return False
        if not ip.is_global:
            return False
    return True


def fetch_web_page_with_meta(
    url: str,
    *,
    max_chars: int = 2200,
    max_bytes: int = 512 * 1024,
    timeout_s: float = 6.0,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, str]:
    """Fetch a public HTTP(S) page preserving Markdown tables and publication date metadata."""
    if not _is_safe_public_url(url):
        raise ValueError("Blocked unsafe or private URL.")
    headers = {
        "User-Agent": _NULLIS_WEB_UA,
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9",
        "Accept-Language": "en-US,en;q=0.9",
    }
    current_url = url
    with httpx.Client(
        timeout=timeout_s,
        follow_redirects=False,
        headers=headers,
        transport=transport,
    ) as client:
        for _ in range(5):
            with client.stream("GET", current_url) as resp:
                if resp.status_code in {301, 302, 303, 307, 308}:
                    loc = resp.headers.get("location") or ""
                    if not loc:
                        raise ValueError("Redirect missing Location header.")
                    next_url = urljoin(current_url, loc)
                    if not _is_safe_public_url(next_url):
                        raise ValueError("Blocked redirect to unsafe or private URL.")
                    current_url = next_url
                    continue
                resp.raise_for_status()
                ctype = (resp.headers.get("content-type") or "").lower()
                enc = resp.encoding or "utf-8"
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes(chunk_size=16384):
                    if not chunk:
                        continue
                    remaining = max_bytes - total
                    if remaining <= 0:
                        break
                    if len(chunk) > remaining:
                        chunks.append(chunk[:remaining])
                        break
                    chunks.append(chunk)
                    total += len(chunk)
                raw_text = b"".join(chunks).decode(enc, errors="replace")
                published_at = ""
                if "html" in ctype or "<html" in raw_text[:400].lower():
                    text, published_at = _extract_structured_html(raw_text)
                else:
                    text = " ".join(raw_text.split())
                return {
                    "text": text[:max_chars].strip(),
                    "published_at": published_at,
                }
        raise ValueError("Too many redirects while fetching web page.")


def fetch_web_page(
    url: str,
    *,
    max_chars: int = 2200,
    max_bytes: int = 512 * 1024,
    timeout_s: float = 6.0,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """Safely fetch and extract readable plain text from a public HTTP(S) page."""
    return fetch_web_page_with_meta(
        url,
        max_chars=max_chars,
        max_bytes=max_bytes,
        timeout_s=timeout_s,
        transport=transport,
    )["text"]


_DEFAULT_FETCH_WEB_PAGE = fetch_web_page
_SKIP_ENRICH_DOMAINS = {"open-meteo.com", "news.google.com", "en.wikipedia.org"}


def enrich_web_results(
    hits: list[dict[str, str]],
    *,
    max_pages: int = 3,
    max_chars: int = 2200,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, str]]:
    """Best-effort concurrent fetch of top search result pages to add grounded page excerpts."""
    enriched: list[dict[str, str]] = [dict(hit) for hit in hits]
    to_fetch: list[tuple[int, str]] = []
    for idx, item in enumerate(enriched):
        url = str(item.get("url") or "").strip()
        domain = str(item.get("domain") or "").strip().lower()
        snip_len = len(str(item.get("snippet") or "").strip())
        skip = bool(item.get("skip_enrich")) or domain in _SKIP_ENRICH_DOMAINS or snip_len >= 500
        if url and not skip and len(to_fetch) < max_pages and "excerpt" not in item:
            to_fetch.append((idx, url))

    if not to_fetch:
        return enriched

    def _pull(pair: tuple[int, str]) -> tuple[int, str, str]:
        _, target_url = pair
        try:
            if fetch_web_page is _DEFAULT_FETCH_WEB_PAGE:
                meta = fetch_web_page_with_meta(
                    target_url, max_chars=max_chars, timeout_s=5.0, transport=transport
                )
                return pair[0], meta.get("text", ""), meta.get("published_at", "")
            raw = fetch_web_page(
                target_url, max_chars=max_chars, timeout_s=5.0, transport=transport
            )
            return pair[0], str(raw or ""), ""
        except Exception:
            return pair[0], "", ""

    if len(to_fetch) == 1:
        idx, excerpt, pub = _pull(to_fetch[0])
        if excerpt:
            enriched[idx]["excerpt"] = excerpt
        if pub and not enriched[idx].get("published_at"):
            enriched[idx]["published_at"] = pub
    else:
        with ThreadPoolExecutor(max_workers=min(3, len(to_fetch))) as pool:
            for idx, excerpt, pub in pool.map(_pull, to_fetch):
                if excerpt:
                    enriched[idx]["excerpt"] = excerpt
                if pub and not enriched[idx].get("published_at"):
                    enriched[idx]["published_at"] = pub
    return enriched
