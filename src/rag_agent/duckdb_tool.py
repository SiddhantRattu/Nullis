"""Read-only embedded DuckDB SQL analytics over workspace CSV and XLSX files."""

from __future__ import annotations

from datetime import date, datetime, time
import json
from pathlib import Path
import re
import threading
from typing import Any

from rag_agent.store import HybridStore

TABULAR_EXTENSIONS = {".csv", ".xlsx", ".xlsm"}

_ALLOWED_START_KEYWORDS = {"select", "with", "describe", "show", "summarize", "explain"}
_FORBIDDEN_KEYWORDS = {
    "insert",
    "update",
    "delete",
    "drop",
    "create",
    "alter",
    "replace",
    "truncate",
    "attach",
    "detach",
    "copy",
    "export",
    "import",
    "pragma",
    "set",
    "reset",
    "call",
    "load",
    "install",
    "vacuum",
    "checkpoint",
    "merge",
    "read_csv",
    "read_csv_auto",
    "read_parquet",
    "read_json",
    "read_json_auto",
    "read_text",
    "read_blob",
    "glob",
    "parquet_scan",
    "csv_scan",
    "getenv",
    "current_setting",
    "duckdb_settings",
    "duckdb_extensions",
}


def _strip_quoted_literals(sql: str) -> str:
    """Replace single- and double-quoted SQL literals with spaces for safe scanning."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"'):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_sql_comments(sql: str) -> str:
    """Remove -- line comments and /* ... */ block comments outside quoted literals."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                out.append(sql[i])
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 1
                        out.append(sql[i])
                        i += 1
                        continue
                    i += 1
                    break
                i += 1
            continue
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            if end == -1:
                raise ValueError("Unterminated SQL block comment.")
            i = end + 2
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def validate_readonly_sql(sql: str) -> str:
    """Validate that SQL is a single read-only query without mutating/external statements."""
    cleaned = _strip_sql_comments(sql or "").strip()
    cleaned = cleaned.rstrip(";").strip()
    if not cleaned:
        raise ValueError("SQL query is empty.")

    unquoted = _strip_quoted_literals(cleaned)
    if ";" in unquoted:
        raise ValueError("Only a single read-only SQL statement is permitted.")

    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", unquoted.lower())
    if not tokens:
        raise ValueError("SQL query contains no valid statement tokens.")

    if tokens[0] not in _ALLOWED_START_KEYWORDS:
        raise ValueError(
            f"Only read-only queries starting with {sorted(_ALLOWED_START_KEYWORDS)} are allowed "
            f"(got '{tokens[0].upper()}')."
        )

    blocked = [tok for tok in tokens if tok in _FORBIDDEN_KEYWORDS]
    if blocked:
        raise ValueError(f"Disallowed SQL operation or function: '{blocked[0].upper()}'.")

    return cleaned


def _sanitize_table_name(raw: str, used: set[str]) -> str:
    base = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_")
    base = re.sub(r"_+", "_", base) or "table"
    if base[0].isdigit():
        base = f"t_{base}"
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _sanitize_col_names(headers: list[Any]) -> list[str]:
    used: set[str] = set()
    cols: list[str] = []
    for idx, raw in enumerate(headers):
        name = str(raw).strip() if raw is not None else ""
        if not name:
            name = f"col_{idx + 1}"
        # Preserve original column casing where valid, only deduplicating exact repeats
        candidate = name
        suffix = 2
        while candidate.lower() in used:
            candidate = f"{name}_{suffix}"
            suffix += 1
        used.add(candidate.lower())
        cols.append(candidate)
    return cols


def _sql_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _normalize_excel_cell(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, (datetime, date, time)):
        return val.isoformat()
    return str(val)


def _infer_duckdb_type(values: list[Any]) -> str:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "VARCHAR"
    if all(isinstance(v, bool) for v in non_null):
        return "BOOLEAN"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "BIGINT"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "DOUBLE"
    return "VARCHAR"


def list_workspace_tables(store: HybridStore) -> list[dict[str, str]]:
    """Return workspace tabular files (.csv/.xlsx/.xlsm) mapped to DuckDB table names."""
    docs = store.list_documents()
    used_names: set[str] = set()
    tables: list[dict[str, str]] = []

    for doc in docs:
        filepath = Path(str(doc.get("path") or doc.get("filepath") or ""))
        ext = filepath.suffix.lower()
        if ext not in TABULAR_EXTENSIONS or not filepath.is_file():
            continue

        if ext == ".csv":
            tname = _sanitize_table_name(filepath.stem, used_names)
            tables.append(
                {
                    "table_name": tname,
                    "filename": str(doc.get("filename") or filepath.name),
                    "filepath": str(filepath),
                    "format": "csv",
                    "sheet": "",
                }
            )
            continue

        # XLSX/XLSM: discover non-empty sheet names without loading entire workbook into RAM
        try:
            import openpyxl

            wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
            try:
                non_empty_sheets = []
                for name in wb.sheetnames:
                    ws = wb[name]
                    if any(any(c is not None for c in row) for row in ws.iter_rows(values_only=True)):
                        non_empty_sheets.append(name)
                single_sheet = len(non_empty_sheets) <= 1
                for sheet_name in non_empty_sheets:
                    raw_name = filepath.stem if single_sheet else f"{filepath.stem}__{sheet_name}"
                    tname = _sanitize_table_name(raw_name, used_names)
                    tables.append(
                        {
                            "table_name": tname,
                            "filename": str(doc.get("filename") or filepath.name),
                            "filepath": str(filepath),
                            "format": "xlsx",
                            "sheet": sheet_name,
                        }
                    )
            finally:
                wb.close()
        except Exception:
            continue

    return tables


def _register_tables(conn: Any, tables: list[dict[str, str]]) -> dict[str, list[str]]:
    """Load CSV and XLSX tables into the given in-memory DuckDB connection."""
    schemas: dict[str, list[str]] = {}
    xlsx_workbooks: dict[str, Any] = {}

    try:
        for entry in tables:
            tname = entry["table_name"]
            fpath = entry["filepath"]
            if entry["format"] == "csv":
                escaped_path = fpath.replace("'", "''")
                conn.execute(
                    f"CREATE TABLE {_sql_ident(tname)} AS "
                    f"SELECT * FROM read_csv_auto('{escaped_path}', header=true, ignore_errors=true)"
                )
            else:
                import openpyxl

                wb = xlsx_workbooks.get(fpath)
                if wb is None:
                    wb = openpyxl.load_workbook(fpath, read_only=True, data_only=True)
                    xlsx_workbooks[fpath] = wb
                ws = wb[entry["sheet"]]
                raw_rows = [
                    list(row)
                    for row in ws.iter_rows(values_only=True)
                    if any(cell is not None and str(cell).strip() != "" for cell in row)
                ]
                if not raw_rows:
                    continue
                headers = _sanitize_col_names(raw_rows[0])
                n_cols = len(headers)
                data_rows: list[tuple[Any, ...]] = []
                for raw in raw_rows[1:]:
                    padded = list(raw[:n_cols]) + [None] * max(0, n_cols - len(raw))
                    data_rows.append(tuple(_normalize_excel_cell(v) for v in padded))

                col_types = [
                    _infer_duckdb_type([r[col_i] for r in data_rows])
                    for col_i in range(n_cols)
                ]
                # Coerce mixed int/str values when inferred VARCHAR
                coerced_rows: list[tuple[Any, ...]] = []
                for row in data_rows:
                    coerced_rows.append(
                        tuple(
                            None
                            if row[i] is None
                            else (str(row[i]) if col_types[i] == "VARCHAR" and not isinstance(row[i], str) else row[i])
                            for i in range(n_cols)
                        )
                    )
                col_defs = ", ".join(
                    f"{_sql_ident(col)} {ctype}" for col, ctype in zip(headers, col_types)
                )
                conn.execute(f"CREATE TABLE {_sql_ident(tname)} ({col_defs})")
                if coerced_rows:
                    placeholders = ", ".join("?" for _ in headers)
                    conn.executemany(
                        f"INSERT INTO {_sql_ident(tname)} VALUES ({placeholders})",
                        coerced_rows,
                    )

            desc_rows = conn.execute(f"DESCRIBE {_sql_ident(tname)}").fetchall()
            schemas[tname] = [f"{r[0]} ({r[1]})" for r in desc_rows]
    finally:
        for wb in xlsx_workbooks.values():
            try:
                wb.close()
            except Exception:
                pass

    return schemas


def _apply_duckdb_security_locks(conn: Any) -> None:
    """Apply defense-in-depth extension, filesystem, resource, and configuration locks."""
    conn.execute("SET autoload_known_extensions = false")
    conn.execute("SET autoinstall_known_extensions = false")
    conn.execute("SET allow_community_extensions = false")
    conn.execute("SET enable_external_access = false")
    conn.execute("SET disabled_filesystems = 'LocalFileSystem'")
    conn.execute("SET memory_limit = '512MB'")
    conn.execute("SET threads = 2")
    conn.execute("SET max_temp_directory_size = '0MB'")
    conn.execute("SET lock_configuration = true")


def execute_table_query(
    store: HybridStore,
    sql: str,
    max_rows: int = 100,
    timeout_seconds: float = 5.0,
    max_result_bytes: int = 2_000_000,
) -> str:
    """Execute a read-only SQL query against registered workspace CSV/XLSX files."""
    try:
        import duckdb
    except ImportError:
        return json.dumps({"error": "duckdb package is not installed."})

    tables = list_workspace_tables(store)
    if not tables:
        return json.dumps(
            {
                "error": "No CSV or XLSX files found on disk in the active workspace.",
                "available_tables": [],
            }
        )

    try:
        cleaned_sql = validate_readonly_sql(sql)
    except ValueError as exc:
        return json.dumps(
            {
                "error": str(exc),
                "available_tables": [
                    {
                        "table_name": t["table_name"],
                        "filename": t["filename"],
                        "sheet": t["sheet"],
                    }
                    for t in tables
                ],
            }
        )

    capped_rows = max(1, min(int(max_rows or 100), 500))
    conn = duckdb.connect(database=":memory:")
    timer: threading.Timer | None = None

    try:
        schemas = _register_tables(conn, tables)
        _apply_duckdb_security_locks(conn)

        timed_out = False

        def _interrupt() -> None:
            nonlocal timed_out
            timed_out = True
            try:
                conn.interrupt()
            except Exception:
                pass

        timer = threading.Timer(float(timeout_seconds), _interrupt)
        timer.daemon = True
        timer.start()

        try:
            cursor = conn.execute(cleaned_sql)
            description = cursor.description or []
            columns = [str(col[0]) for col in description]
            fetched = cursor.fetchmany(capped_rows + 1)
        except Exception as exc:
            if timed_out:
                return json.dumps(
                    {
                        "error": f"Query timed out after {timeout_seconds:.1f}s.",
                        "available_tables": schemas,
                    }
                )
            return json.dumps(
                {
                    "error": f"SQL error: {exc}",
                    "available_tables": schemas,
                }
            )
        finally:
            if timer is not None:
                timer.cancel()

        truncated = len(fetched) > capped_rows
        rows_slice = fetched[:capped_rows]
        records = [dict(zip(columns, row)) for row in rows_slice]
        table_meta = {
            t["table_name"]: {
                "filename": t["filename"],
                "sheet": t["sheet"],
                "columns": schemas.get(t["table_name"], []),
            }
            for t in tables
        }

        payload: dict[str, Any] = {
            "columns": columns,
            "row_count": len(records),
            "truncated": truncated,
            "max_rows": capped_rows,
            "rows": records,
            "available_tables": table_meta,
        }
        rendered = json.dumps(payload, indent=2, default=str)
        byte_limit = max(4096, int(max_result_bytes))
        if len(rendered.encode("utf-8")) > byte_limit:
            while records and len(rendered.encode("utf-8")) > byte_limit:
                # Halve remaining rows quickly until serialized JSON fits within byte budget
                keep = len(records) // 2
                records = records[:keep]
                payload["rows"] = records
                payload["row_count"] = len(records)
                payload["truncated"] = True
                payload["byte_truncated"] = True
                rendered = json.dumps(payload, indent=2, default=str)
        return rendered
    finally:
        conn.close()
