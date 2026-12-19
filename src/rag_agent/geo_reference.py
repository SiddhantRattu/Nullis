"""Offline Nullis Geo standards lookup (SQLite + FTS5) and deterministic QA/QC validators."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from rag_agent.config import default_data_root

DEFAULT_GEO_REF_DB_REL = Path("geo") / "reference_db.sqlite"
GEO_REF_HF_REPO = "siddhantrattu/nullis-apex-geo-15b"
GEO_REF_HF_FILE = "nullis_app/reference_db.sqlite"

_EXACT_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bEPSG\s*:\s*(\d{3,6})\b", re.IGNORECASE),
    re.compile(r"\b(WHO_[A-Za-z0-9_]+)\b", re.IGNORECASE),
    re.compile(r"\b(EPA_[A-Za-z0-9_]+)\b", re.IGNORECASE),
    re.compile(r"\b(dwc:[A-Za-z_][A-Za-z0-9_]*)\b", re.IGNORECASE),
    re.compile(r"\b(STAC_[A-Za-z0-9_]+)\b", re.IGNORECASE),
    re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b"),
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_.:-]+")
_PURE_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")
_FTS_RESERVED = frozenset({"and", "or", "not", "near"})
_MEASUREMENT_UNITS = frozenset(
    {"ng", "ug", "mg", "kg", "ml", "dl", "ppm", "ppb", "ppt", "m3", "cm", "mm", "km", "hz", "pa", "kpa", "mpa"}
)
_STOP_WORDS = frozenset(
    {
        "the",
        "for",
        "and",
        "of",
        "in",
        "is",
        "are",
        "was",
        "were",
        "to",
        "a",
        "an",
        "by",
        "what",
        "which",
        "how",
        "much",
        "many",
        "with",
        "from",
        "well",
        "measured",
        "exceed",
        "exceeded",
        "exceeding",
        "does",
        "use",
        "this",
        "that",
        "about",
        "into",
        "over",
        "than",
        "then",
        "check",
        "limit",
        "limits",
        "required",
    }
)

_FENCED_JSON_RE = re.compile(r"```(?:json|geojson)\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_LAT_PROSE_RE = re.compile(
    r"\b(?:lat|latitude)\b\s*(?:=|:|is|of)?\s*(?:approximately|approx\.?|about|around)?\s*(-?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_LON_PROSE_RE = re.compile(
    r"\b(?:lon|lng|longitude)\b\s*(?:=|:|is|of)?\s*(?:approximately|approx\.?|about|around)?\s*(-?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_PH_PROSE_RE = re.compile(
    r"\bpH\b\s*(?:=|:|is|of)?\s*(?:approximately|approx\.?|about|around)?\s*(-?\d+(?:\.\d+)?)\b"
)
_NDVI_PROSE_RE = re.compile(
    r"\bNDVI\b\s*(?:=|:|is|of)?\s*(?:approximately|approx\.?|about|around)?\s*(-?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)


def resolve_geo_reference_db_path(
    configured_path: str = "",
    *,
    data_root: Path | None = None,
) -> Path:
    """Resolve the path to the offline Geo standards SQLite DB."""
    cleaned = str(configured_path or "").strip()
    if cleaned:
        return Path(cleaned).expanduser()
    base = data_root if data_root is not None else default_data_root()
    return Path(base) / DEFAULT_GEO_REF_DB_REL


def _sqlite_ro_uri(db_path: Path) -> str:
    resolved = Path(db_path).resolve()
    posix = resolved.as_posix()
    encoded = quote(posix, safe="/:")
    if encoded.startswith("/"):
        return f"file://{encoded}?mode=ro"
    return f"file:///{encoded}?mode=ro"


def create_reference_db(db_path: Path | str, entries: list[dict[str, Any]]) -> Path:
    """Create or overwrite a canonical Geo reference SQLite + FTS5 DB from entry dicts."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    conn = sqlite3.connect(str(target))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT NOT NULL,
                code TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                details TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_entries_code ON entries(code)")
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
                domain,
                code,
                title,
                summary,
                details,
                content='entries',
                content_rowid='id'
            )
            """
        )
        rows = [
            (
                str(item.get("domain") or "geo").strip(),
                str(item.get("code") or "").strip(),
                str(item.get("title") or "").strip(),
                str(item.get("summary") or "").strip(),
                str(item.get("details") or "").strip(),
            )
            for item in entries
            if str(item.get("code") or "").strip()
        ]
        conn.executemany(
            "INSERT INTO entries(domain, code, title, summary, details) VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        conn.execute(
            "INSERT INTO entries_fts(rowid, domain, code, title, summary, details) "
            "SELECT id, domain, code, title, summary, details FROM entries"
        )
        conn.commit()
    finally:
        conn.close()
    return target


_DOMAIN_LABELS: dict[str, str] = {
    "epsg_crs": "EPSG",
    "cf_standard_name": "CF-1.8",
    "cf_standard_names": "CF-1.8",
    "darwin_core": "DwC",
    "stac_spec": "STAC",
    "who_epa": "WHO/EPA",
}


def format_lookup_block(hits: list[dict[str, Any]], max_chars: int = 900) -> str:
    """Format compact `Nullis Reference Lookup:` lines safe for 2K-context 135M and 4B models."""
    if not hits or max_chars <= 0:
        return ""
    header = "Nullis Reference Lookup:"
    lines: list[str] = [header]
    used = len(header)
    for hit in hits:
        raw_domain = str(hit.get("domain") or "geo").strip()
        domain = _DOMAIN_LABELS.get(raw_domain.lower(), raw_domain)
        code = str(hit.get("code") or "").strip()
        title = str(hit.get("title") or "").strip()
        summary = str(hit.get("summary") or "").strip()
        details = str(hit.get("details") or "").strip()
        head = f"- [{domain}] {code}"
        if title and title.lower() != code.lower():
            head = f"{head} ({title})"
            dup_prefix = f"{code} ({title})"
            if summary.lower().startswith(dup_prefix.lower()):
                summary = summary[len(dup_prefix) :].lstrip(" .:-")
        body_parts = [p for p in (summary, details) if p]
        body = " ".join(body_parts).strip()
        line = f"{head}: {body}" if body else head
        needed = 1 + len(line)
        if used + needed > max_chars:
            rem = max_chars - used - 4
            if rem > 24 and len(lines) == 1:
                lines.append(line[:rem].rstrip() + "...")
            break
        lines.append(line)
        used += needed
    if len(lines) <= 1:
        return ""
    return "\n".join(lines)


class GeoReferenceStore:
    """Read-only SQLite + FTS5 standards store for instant (<1 ms) Geo grounding."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._entry_cols: list[str] = []
        self._fts_cols: list[str] = []
        self._cached_count: int | None = None
        self.last_latency_ms: float = 0.0

    def _ensure_conn(self) -> sqlite3.Connection | None:
        if not self.db_path.is_file():
            return None
        with self._lock:
            if self._conn is not None:
                return self._conn
            try:
                conn = sqlite3.connect(
                    _sqlite_ro_uri(self.db_path),
                    uri=True,
                    check_same_thread=False,
                    timeout=2.0,
                )
                conn.row_factory = sqlite3.Row
                entry_info = conn.execute("PRAGMA table_info(entries)").fetchall()
                fts_info = conn.execute("PRAGMA table_info(entries_fts)").fetchall()
                self._entry_cols = [str(r["name"]) for r in entry_info if r["name"]]
                self._fts_cols = [str(r["name"]) for r in fts_info if r["name"]]
                if not self._entry_cols:
                    conn.close()
                    return None
                self._conn = conn
                return self._conn
            except sqlite3.Error:
                return None

    def is_ready(self) -> bool:
        """Return True when the SQLite standards DB exists and opens cleanly."""
        return self._ensure_conn() is not None

    def row_count(self) -> int:
        """Return total number of verified rows inside `entries` (0 when missing)."""
        if self._cached_count is not None:
            return self._cached_count
        with self._lock:
            conn = self._ensure_conn()
            if conn is None:
                return 0
            try:
                row = conn.execute("SELECT COUNT(*) FROM entries").fetchone()
                count = int(row[0]) if row else 0
                self._cached_count = count
                return count
            except sqlite3.Error:
                return 0

    def close(self) -> None:
        """Close underlying SQLite connection if open."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._conn = None

    @staticmethod
    def _extract_exact_codes(query: str) -> list[str]:
        q = str(query or "")
        codes: list[str] = []
        seen: set[str] = set()

        def _add(val: str) -> None:
            norm = val.strip()
            low = norm.lower()
            if norm and low not in seen:
                seen.add(low)
                codes.append(norm)

        for pat in _EXACT_CODE_PATTERNS:
            for match in pat.finditer(q):
                raw = match.group(1) if match.groups() else match.group(0)
                if pat is _EXACT_CODE_PATTERNS[0]:
                    _add(f"EPSG:{raw}")
                else:
                    _add(raw)
        return codes

    @staticmethod
    def _build_fts_queries(query: str) -> list[str]:
        raw_tokens: list[str] = []
        for tok in _TOKEN_RE.findall(str(query or "")):
            expanded = [tok]
            if any(sep in tok for sep in (":", "-", ".")):
                expanded.extend(part for part in re.split(r"[:.-]+", tok) if len(part) >= 2)
            for item in expanded:
                cleaned = item.replace('"', "").strip()
                low = cleaned.lower()
                if (
                    len(cleaned) < 2
                    or low in _FTS_RESERVED
                    or low in _STOP_WORDS
                    or low in _MEASUREMENT_UNITS
                    or _PURE_NUMBER_RE.match(cleaned)
                ):
                    continue
                quoted = f'"{cleaned}"'
                if quoted not in raw_tokens:
                    raw_tokens.append(quoted)
                if len(raw_tokens) >= 24:
                    break
            if len(raw_tokens) >= 24:
                break
        if not raw_tokens:
            return []
        queries: list[str] = []
        if 2 <= len(raw_tokens) <= 4:
            queries.append(" AND ".join(raw_tokens))
        queries.append(" OR ".join(raw_tokens))
        return queries

    def _normalize_row(
        self,
        row: sqlite3.Row,
        *,
        match_type: str,
        score: float,
    ) -> dict[str, Any]:
        keys = set(row.keys())
        domain = str(row["domain"] if "domain" in keys else (row["category"] if "category" in keys else "geo"))
        code = str(row["code"] if "code" in keys else "")
        title = str(row["title"] if "title" in keys else (row["name"] if "name" in keys else code))
        summary = str(
            row["summary"]
            if "summary" in keys
            else (row["description"] if "description" in keys else (row["definition"] if "definition" in keys else ""))
        )
        details = str(
            row["details"]
            if "details" in keys
            else (row["units"] if "units" in keys else (row["notes"] if "notes" in keys else ""))
        )
        return {
            "domain": domain,
            "code": code,
            "title": title,
            "summary": summary,
            "details": details,
            "match_type": match_type,
            "score": round(float(score), 4),
        }

    def _bm25_expr(self) -> str:
        n_cols = len(self._fts_cols)
        if n_cols == 5:
            return "bm25(entries_fts, 1.0, 10.0, 5.0, 1.0, 1.0)"
        if n_cols > 0:
            weights = [1.0] * n_cols
            if n_cols >= 2:
                weights[1] = 10.0
            if n_cols >= 3:
                weights[2] = 5.0
            return f"bm25(entries_fts, {', '.join(f'{w:.1f}' for w in weights)})"
        return "bm25(entries_fts)"

    def lookup_with_timing(self, query: str, limit: int = 3) -> dict[str, Any]:
        """Run exact-code fast path + weighted FTS5 fallback and measure latency_ms."""
        t0 = time.perf_counter()
        cap = max(1, min(int(limit or 3), 20))
        q = str(query or "").strip()
        if not q:
            self.last_latency_ms = 0.0
            return {"query": q, "hits": [], "latency_ms": 0.0}
        hits: list[dict[str, Any]] = []
        seen_codes: set[str] = set()

        with self._lock:
            conn = self._ensure_conn()
            if conn is None:
                self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return {"query": q, "hits": [], "latency_ms": self.last_latency_ms}
            code_col = "code" if "code" in self._entry_cols else self._entry_cols[0]
            exact_codes = self._extract_exact_codes(q)
            for code in exact_codes:
                if len(hits) >= cap:
                    break
                try:
                    row = conn.execute(
                        f"SELECT * FROM entries WHERE {code_col} = ? LIMIT 1",
                        (code,),
                    ).fetchone()
                    if row is None:
                        row = conn.execute(
                            f"SELECT * FROM entries WHERE lower({code_col}) = lower(?) LIMIT 1",
                            (code,),
                        ).fetchone()
                except sqlite3.Error:
                    row = None
                if row is not None:
                    norm = self._normalize_row(row, match_type="exact", score=100.0)
                    c_key = norm["code"].lower()
                    if c_key and c_key not in seen_codes:
                        seen_codes.add(c_key)
                        hits.append(norm)

            skip_fts_after_exact = False
            if exact_codes and len(hits) >= len(exact_codes):
                stripped = q
                for code in exact_codes:
                    stripped = re.sub(re.escape(code), " ", stripped, flags=re.IGNORECASE)
                rem_tokens = [
                    tok.lower()
                    for tok in re.findall(r"[A-Za-z][A-Za-z0-9_:-]{1,}", stripped)
                    if tok.lower() not in _STOP_WORDS
                    and tok.lower()
                    not in {
                        "epsg",
                        "crs",
                        "code",
                        "projection",
                        "datum",
                        "define",
                        "explain",
                        "describe",
                        "details",
                        "info",
                        "information",
                        "standard",
                        "reference",
                        "meaning",
                        "tell",
                        "give",
                        "show",
                        "compare",
                        "vs",
                        "versus",
                    }
                ]
                skip_fts_after_exact = len(rem_tokens) == 0

            if not skip_fts_after_exact and len(hits) < cap and self._fts_cols:
                bm25_sql = self._bm25_expr()
                for fts_q in self._build_fts_queries(q):
                    if len(hits) >= cap:
                        break
                    try:
                        rows = conn.execute(
                            f"""
                            SELECT entries.*, {bm25_sql} AS rank_score
                            FROM entries_fts
                            JOIN entries ON entries.rowid = entries_fts.rowid
                            WHERE entries_fts MATCH ?
                            ORDER BY rank_score ASC
                            LIMIT ?
                            """,
                            (fts_q, cap * 2),
                        ).fetchall()
                    except sqlite3.Error:
                        rows = []
                    for row in rows:
                        norm = self._normalize_row(
                            row,
                            match_type="fts5",
                            score=-float(row["rank_score"]) if row["rank_score"] is not None else 0.0,
                        )
                        c_key = norm["code"].lower()
                        if c_key and c_key not in seen_codes:
                            seen_codes.add(c_key)
                            hits.append(norm)
                            if len(hits) >= cap:
                                break

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        for item in hits:
            item["latency_ms"] = elapsed_ms
        self.last_latency_ms = elapsed_ms
        return {"query": q, "hits": hits[:cap], "latency_ms": elapsed_ms}

    def lookup(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        """Query exact codes first then weighted FTS5 bm25, returning up to `limit` hits."""
        return self.lookup_with_timing(query, limit=limit)["hits"]

    @staticmethod
    def format_lookup_block(hits: list[dict[str, Any]], max_chars: int = 900) -> str:
        """Delegate to module-level format_lookup_block helper."""
        return format_lookup_block(hits, max_chars=max_chars)


def _check_json_geo_bounds(obj: Any, warnings: list[str]) -> None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            k_low = str(key).lower()
            if k_low in {"lat", "latitude"} and isinstance(val, (int, float)) and not isinstance(val, bool):
                if abs(float(val)) > 90.0:
                    warnings.append(f"Out-of-range latitude ({val}) in JSON payload: expected [-90, 90].")
            elif k_low in {"lon", "lng", "longitude"} and isinstance(val, (int, float)) and not isinstance(val, bool):
                if abs(float(val)) > 180.0:
                    warnings.append(f"Out-of-range longitude ({val}) in JSON payload: expected [-180, 180].")
            elif k_low == "bbox" and isinstance(val, list) and len(val) in {4, 6}:
                try:
                    nums = [float(x) for x in val]
                    if len(nums) == 4:
                        minx, miny, maxx, maxy = nums
                    else:
                        minx, miny, _, maxx, maxy, _ = nums
                    if abs(minx) <= 360 and abs(maxx) <= 360 and abs(miny) <= 360 and abs(maxy) <= 360:
                        if abs(minx) > 180 or abs(maxx) > 180:
                            warnings.append(f"Out-of-range bbox longitude in JSON payload: {val}.")
                        if abs(miny) > 90 or abs(maxy) > 90:
                            warnings.append(f"Out-of-range bbox latitude in JSON payload: {val}.")
                except (TypeError, ValueError):
                    pass
            elif k_low == "coordinates" and isinstance(val, list):
                _check_coord_array(val, warnings)
            else:
                _check_json_geo_bounds(val, warnings)
    elif isinstance(obj, list):
        for item in obj:
            _check_json_geo_bounds(item, warnings)


def _check_coord_array(arr: list[Any], warnings: list[str]) -> None:
    if len(arr) >= 2 and isinstance(arr[0], (int, float)) and isinstance(arr[1], (int, float)):
        lon, lat = float(arr[0]), float(arr[1])
        if abs(lat) > 90.0 and abs(lon) <= 360.0:
            warnings.append(f"Out-of-range GeoJSON coordinate latitude ({lat}): expected [-90, 90].")
        if abs(lon) > 180.0 and abs(lon) <= 360.0 and abs(lat) <= 90.0:
            warnings.append(f"Out-of-range GeoJSON coordinate longitude ({lon}): expected [-180, 180].")
        return
    for item in arr:
        if isinstance(item, list):
            _check_coord_array(item, warnings)


def validate_geo_output(user_text: str, answer_text: str) -> list[str]:
    """Deterministic zero-LLM post-validator for STAC/GeoJSON syntax and physical Geo bounds."""
    del user_text
    text = str(answer_text or "")
    if not text.strip():
        return []
    warnings: list[str] = []

    for match in _FENCED_JSON_RE.finditer(text):
        raw_block = match.group(1).strip()
        if not raw_block:
            continue
        try:
            parsed = json.loads(raw_block)
            _check_json_geo_bounds(parsed, warnings)
        except json.JSONDecodeError as exc:
            warnings.append(f"Invalid JSON block in response ({exc.msg} at line {exc.lineno}).")

    for m in _LAT_PROSE_RE.finditer(text):
        try:
            val = float(m.group(1))
        except ValueError:
            continue
        if abs(val) > 90.0:
            warnings.append(f"Out-of-range latitude ({m.group(1)}): expected [-90, 90] degrees.")

    for m in _LON_PROSE_RE.finditer(text):
        try:
            val = float(m.group(1))
        except ValueError:
            continue
        if abs(val) > 180.0:
            warnings.append(f"Out-of-range longitude ({m.group(1)}): expected [-180, 180] degrees.")

    for m in _PH_PROSE_RE.finditer(text):
        try:
            val = float(m.group(1))
        except ValueError:
            continue
        if val < 0.0 or val > 14.0:
            warnings.append(f"Out-of-range pH value ({m.group(1)}): expected physical bounds [0, 14].")

    for m in _NDVI_PROSE_RE.finditer(text):
        try:
            val = float(m.group(1))
        except ValueError:
            continue
        if val < -1.0 or val > 1.0:
            warnings.append(f"Out-of-range NDVI value ({m.group(1)}): expected normalized bounds [-1, 1].")

    deduped: list[str] = []
    for item in warnings:
        if item not in deduped:
            deduped.append(item)
    return deduped
