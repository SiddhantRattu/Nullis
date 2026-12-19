"""Local SQLite + NumPy + BM25 hybrid retrieval store."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from rag_agent.ingestion import ChunkRecord, DocumentMeta

_TOKEN_RE = re.compile(r"[^\W_]+(?:[._-][^\W_]+)*", re.UNICODE)


class EmbeddingMismatchError(RuntimeError):
    """Raised when the configured embedding model/dimension mismatches the index."""


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving compound technical identifiers and their parts."""
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        if any(sep in tok for sep in ("-", "_", ".")):
            for part in re.split(r"[-_.]+", tok):
                if part:
                    tokens.append(part)
    return tokens


class HybridStore:
    """Persistent hybrid store combining dense embeddings, BM25, and SQLite metadata."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.index_dir / "store.db"
        self.emb_path = self.index_dir / "embeddings.npy"

        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.execute("PRAGMA busy_timeout=5000")
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
        except Exception:
            pass
        self._vec_enabled = self._try_load_sqlite_vec()
        self.vector_backend = "sqlite-vec" if self._vec_enabled else "numpy"
        self.binary_shortlist_threshold: int = 10_000
        self._fts5_enabled = False
        self.lexical_backend = "bm25"
        self._init_schema()

        self._embeddings: np.ndarray | None = None
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus: list[set[str]] = []
        self._bm25_row_indices: list[int] = []
        self._chunk_cache: dict[int, dict[str, Any]] = {}

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS collection_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                indexed_at TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS chunks (
                row_idx INTEGER PRIMARY KEY,
                doc_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                page INTEGER NOT NULL,
                section TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                contextual_text TEXT NOT NULL,
                archived INTEGER NOT NULL DEFAULT 0,
                version INTEGER NOT NULL DEFAULT 1,
                superseded_at TEXT NOT NULL DEFAULT '',
                bbox_json TEXT NOT NULL DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_doc_chunk
            ON chunks (doc_id, chunk_index);

            CREATE TABLE IF NOT EXISTS document_pages (
                doc_id TEXT NOT NULL,
                page INTEGER NOT NULL,
                page_sha256 TEXT NOT NULL,
                PRIMARY KEY (doc_id, page)
            );
            """
        )
        self._ensure_column("documents", "version", "INTEGER NOT NULL DEFAULT 1")
        self._ensure_column("chunks", "archived", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("chunks", "version", "INTEGER NOT NULL DEFAULT 1")
        self._ensure_column("chunks", "superseded_at", "TEXT NOT NULL DEFAULT ''")
        self._ensure_column("chunks", "bbox_json", "TEXT NOT NULL DEFAULT ''")
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_doc_archived ON chunks (doc_id, archived, chunk_index)"
        )
        try:
            self.conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                USING fts5(contextual_text, tokenize="unicode61 tokenchars '-_.'")
                """
            )
            self._fts5_enabled = True
            self.lexical_backend = "fts5"
        except Exception:
            self._fts5_enabled = False
            self.lexical_backend = "bm25"
        self.conn.commit()

    def _ensure_column(self, table: str, column: str, ddl_type: str) -> None:
        cols = {
            str(r["name"])
            for r in self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in cols:
            self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}")

    def close(self) -> None:
        self.conn.close()

    def _invalidate_caches(self) -> None:
        self._embeddings = None
        self._bm25 = None
        self._bm25_corpus = []
        self._bm25_row_indices = []
        self._chunk_cache.clear()

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute(
            "SELECT value FROM collection_meta WHERE key = ?", (key,)
        ).fetchone()
        return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO collection_meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def get_embed_info(self) -> tuple[str | None, int | None]:
        model = self.get_meta("embed_model")
        raw_dim = self.get_meta("embed_dim")
        dim = int(raw_dim) if raw_dim is not None else None
        if dim is None and self._vec_enabled and self._has_vec_table():
            row = self.conn.execute(
                "SELECT length(embedding) AS nbytes FROM vec_chunks LIMIT 1"
            ).fetchone()
            if row and row["nbytes"]:
                nbytes = int(row["nbytes"])
                dim = nbytes if self._vec_storage_mode() == "int8" else (nbytes // 4)
        if dim is None:
            emb = self._load_embeddings()
            if emb.ndim == 2 and emb.shape[0] > 0:
                dim = int(emb.shape[1])
        return model, dim

    def record_embed_info(self, embed_model: str, embed_dim: int) -> None:
        self.set_meta("embed_model", embed_model)
        self.set_meta("embed_dim", str(embed_dim))

    def validate_embed_compatibility(
        self, embed_model: str, embed_dim: int | None = None
    ) -> None:
        """Ensure configured embedding model/dimension matches any existing chunks."""
        if self.total_chunks() == 0:
            return
        stored_model, stored_dim = self.get_embed_info()
        if stored_model and stored_model != embed_model:
            raise EmbeddingMismatchError(
                f"Workspace index uses embedding model '{stored_model}', "
                f"but configured model is '{embed_model}'. "
                "Re-index with `ingest --force` or switch to a new workspace."
            )
        if embed_dim is not None and stored_dim is not None and stored_dim != embed_dim:
            raise EmbeddingMismatchError(
                f"Workspace index embedding dimension is {stored_dim}, "
                f"but model '{embed_model}' produced {embed_dim}. "
                "Re-index with `ingest --force` or switch to a new workspace."
            )

    def clear(self) -> None:
        """Remove all indexed documents, chunks, metadata, and embeddings."""
        with self.conn:
            if self._vec_enabled:
                self.conn.execute("DROP TABLE IF EXISTS vec_chunks")
                self.conn.execute("DROP TABLE IF EXISTS vec_chunks_bin")
            if self._fts5_enabled:
                self.conn.execute("DELETE FROM chunks_fts")
            self.conn.execute("DELETE FROM chunks")
            self.conn.execute("DELETE FROM document_pages")
            self.conn.execute("DELETE FROM documents")
            self.conn.execute("DELETE FROM collection_meta")
        if self.emb_path.exists():
            self.emb_path.unlink()
        self._invalidate_caches()

    def reembed_all(self, embedder: Any, embed_model: str) -> dict[str, Any]:
        """Recompute vector embeddings for all active chunks using the current embedder."""
        rows = self.conn.execute(
            "SELECT row_idx, contextual_text FROM chunks WHERE archived = 0 ORDER BY row_idx ASC"
        ).fetchall()
        doc_count = len(self.list_documents())
        if not rows:
            with self.conn:
                if self._vec_enabled:
                    self.conn.execute("DROP TABLE IF EXISTS vec_chunks")
                    self.conn.execute("DROP TABLE IF EXISTS vec_chunks_bin")
                self.conn.execute(
                    "DELETE FROM collection_meta WHERE key IN ('embed_model', 'embed_dim')"
                )
            if self.emb_path.exists():
                self.emb_path.unlink()
            self._invalidate_caches()
            return {
                "documents": doc_count,
                "chunks": 0,
                "embed_model": embed_model,
                "embed_dim": 0,
            }

        texts = [str(r["contextual_text"] or "") for r in rows]
        row_indices = [int(r["row_idx"]) for r in rows]
        vecs_parts: list[np.ndarray] = []
        batch_size = 64
        for start in range(0, len(texts), batch_size):
            batch_emb = np.asarray(
                embedder.embed_documents(texts[start : start + batch_size]),
                dtype=np.float32,
            )
            if batch_emb.ndim != 2 or batch_emb.shape[0] != len(texts[start : start + batch_size]):
                raise ValueError("Embedder returned unexpected embedding tensor shape during re-index.")
            vecs_parts.append(batch_emb)
        embs = np.vstack(vecs_parts).astype(np.float32, copy=False)
        dim = int(embs.shape[1])
        if dim <= 0:
            raise ValueError("Embedder produced zero-dimensional embeddings.")

        with self.conn:
            if self._vec_enabled:
                self.conn.execute("DROP TABLE IF EXISTS vec_chunks")
                self.conn.execute("DROP TABLE IF EXISTS vec_chunks_bin")
                self._ensure_vec_table(dim)
                vec_mode = self._vec_storage_mode()
                if vec_mode == "int8":
                    vec_rows = [
                        (r_idx, self._serialize_vec_int8(embs[i]))
                        for i, r_idx in enumerate(row_indices)
                    ]
                    self.conn.executemany(
                        "INSERT INTO vec_chunks (row_idx, embedding) VALUES (?, vec_int8(?))",
                        vec_rows,
                    )
                else:
                    vec_rows = [
                        (r_idx, self._serialize_vec(embs[i]))
                        for i, r_idx in enumerate(row_indices)
                    ]
                    self.conn.executemany(
                        "INSERT INTO vec_chunks (row_idx, embedding) VALUES (?, ?)",
                        vec_rows,
                    )
                if dim % 8 == 0 and self._ensure_vec_bin_table(dim):
                    bin_rows = [
                        (r_idx, self._pack_vec_binary(embs[i]))
                        for i, r_idx in enumerate(row_indices)
                    ]
                    self.conn.executemany(
                        "INSERT INTO vec_chunks_bin (row_idx, embedding) VALUES (?, vec_bit(?))",
                        bin_rows,
                    )
            else:
                max_row_idx = max(row_indices)
                full = np.zeros((max_row_idx + 1, dim), dtype=np.float32)
                for i, r_idx in enumerate(row_indices):
                    full[r_idx] = embs[i]
                tmp_emb = self.emb_path.with_name(f".{self.emb_path.name}.{uuid.uuid4().hex[:8]}.tmp")
                try:
                    with open(tmp_emb, "wb") as fh:
                        np.save(fh, full)
                    os.replace(tmp_emb, self.emb_path)
                finally:
                    tmp_emb.unlink(missing_ok=True)
            self.record_embed_info(embed_model, dim)

        if self._vec_enabled and self.emb_path.exists():
            self.emb_path.unlink()
        self._invalidate_caches()
        return {
            "documents": doc_count,
            "chunks": len(rows),
            "embed_model": embed_model,
            "embed_dim": dim,
        }

    def _try_load_sqlite_vec(self) -> bool:
        try:
            import sqlite_vec

            self.conn.enable_load_extension(True)
            try:
                sqlite_vec.load(self.conn)
            finally:
                try:
                    self.conn.enable_load_extension(False)
                except Exception:
                    pass
            self.conn.execute("SELECT vec_version()").fetchone()
            return True
        except Exception:
            return False

    def _has_vec_table(self) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vec_chunks'"
        ).fetchone()
        return row is not None

    def _has_vec_bin_table(self) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vec_chunks_bin'"
        ).fetchone()
        return row is not None

    def _vec_storage_mode(self) -> str:
        """Inspect vec_chunks DDL and return 'int8' or legacy 'float32'."""
        row = self.conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='vec_chunks'"
        ).fetchone()
        ddl = str(row["sql"]).lower() if row and row["sql"] else ""
        if "int8[" in ddl:
            return "int8"
        if "float[" in ddl:
            return "float32"
        return "int8"

    def _ensure_vec_table(self, dim: int) -> None:
        if not self._vec_enabled or dim <= 0 or self._has_vec_table():
            return
        self.conn.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0("
            f"row_idx INTEGER PRIMARY KEY, embedding int8[{int(dim)}] distance_metric=cosine)"
        )

    def _ensure_vec_bin_table(self, dim: int) -> bool:
        if not self._vec_enabled or dim <= 0 or dim % 8 != 0:
            return False
        if self._has_vec_bin_table():
            return True
        try:
            self.conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks_bin USING vec0("
                f"row_idx INTEGER PRIMARY KEY, embedding bit[{int(dim)}])"
            )
            return True
        except Exception:
            return False

    @staticmethod
    def _pack_vec_binary(vec: np.ndarray) -> bytes:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        bits = (arr >= 0.0).astype(np.uint8)
        return np.packbits(bits, bitorder="little").tobytes()

    def optimize_fts(self) -> bool:
        """Run SQLite FTS5 optimize maintenance command when FTS5 is active."""
        if not self._fts5_enabled:
            return False
        with self.conn:
            self.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")
        return True

    @staticmethod
    def _serialize_vec(vec: np.ndarray) -> bytes:
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return np.asarray(arr, dtype="<f4").tobytes()

    @staticmethod
    def _serialize_vec_int8(vec: np.ndarray) -> bytes:
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return np.clip(np.round(arr * 127.0), -127, 127).astype(np.int8).tobytes()

    @staticmethod
    def _decode_vec_blob(blob: bytes, mode: str) -> np.ndarray:
        if mode == "int8":
            return (np.frombuffer(blob, dtype=np.int8).astype(np.float32) / 127.0).copy()
        return np.frombuffer(blob, dtype="<f4").copy()

    def _ensure_fts_synced(self) -> None:
        if not self._fts5_enabled:
            return
        c_row = self.conn.execute("SELECT COUNT(*) FROM chunks WHERE archived = 0").fetchone()
        if not c_row or int(c_row[0]) == 0:
            return
        f_row = self.conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()
        if f_row and int(f_row[0]) == 0:
            with self.conn:
                self.conn.execute(
                    "INSERT INTO chunks_fts(rowid, contextual_text) "
                    "SELECT row_idx, contextual_text FROM chunks WHERE archived = 0"
                )

    def _ensure_vec_migrated(self) -> None:
        """Backfill legacy embeddings.npy into int8/bit sqlite-vec tables inside store.db."""
        if not self._vec_enabled:
            return
        if self._has_vec_table():
            if not self._has_vec_bin_table():
                rows = self.conn.execute(
                    "SELECT row_idx, embedding FROM vec_chunks ORDER BY row_idx ASC"
                ).fetchall()
                if rows:
                    mode = self._vec_storage_mode()
                    sample = self._decode_vec_blob(rows[0]["embedding"], mode)
                    dim = int(sample.size)
                    if dim > 0 and dim % 8 == 0:
                        with self.conn:
                            if self._ensure_vec_bin_table(dim):
                                bin_rows = [
                                    (int(r["row_idx"]), self._pack_vec_binary(self._decode_vec_blob(r["embedding"], mode)))
                                    for r in rows
                                ]
                                self.conn.executemany(
                                    "INSERT OR REPLACE INTO vec_chunks_bin (row_idx, embedding) VALUES (?, vec_bit(?))",
                                    bin_rows,
                                )
            return
        if not self.emb_path.exists():
            return
        embs = self._load_embeddings()
        if embs.ndim != 2 or embs.shape[0] == 0:
            return
        rows = self.conn.execute(
            "SELECT row_idx FROM chunks WHERE archived = 0 ORDER BY row_idx ASC"
        ).fetchall()
        row_indices = [int(r["row_idx"]) for r in rows]
        if not row_indices or any(idx < 0 or idx >= embs.shape[0] for idx in row_indices):
            return

        dim = int(embs.shape[1])
        with self.conn:
            self._ensure_vec_table(dim)
            payload = [(idx, self._serialize_vec_int8(embs[idx])) for idx in row_indices]
            self.conn.executemany(
                "INSERT INTO vec_chunks (row_idx, embedding) VALUES (?, vec_int8(?))",
                payload,
            )
            if dim % 8 == 0 and self._ensure_vec_bin_table(dim):
                bin_payload = [(idx, self._pack_vec_binary(embs[idx])) for idx in row_indices]
                self.conn.executemany(
                    "INSERT INTO vec_chunks_bin (row_idx, embedding) VALUES (?, vec_bit(?))",
                    bin_payload,
                )
            if self.get_meta("embed_dim") is None:
                self.set_meta("embed_dim", str(dim))

        try:
            self.emb_path.unlink()
        except OSError:
            pass
        self._embeddings = None

    def get_document_sha256(self, doc_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT sha256 FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return str(row["sha256"]) if row else None

    def get_document_page_hashes(self, doc_id: str) -> dict[int, str]:
        """Return mapping of 1-based page number -> stored per-page SHA-256 hash."""
        rows = self.conn.execute(
            "SELECT page, page_sha256 FROM document_pages WHERE doc_id = ?",
            (doc_id,),
        ).fetchall()
        return {int(r["page"]): str(r["page_sha256"]) for r in rows}

    def get_document_chunks_and_vectors_by_page(
        self, doc_id: str
    ) -> dict[int, list[tuple[ChunkRecord, np.ndarray]]]:
        """Return stored (ChunkRecord, float32 vector) pairs grouped by 1-based page."""
        if self._vec_enabled:
            self._ensure_vec_migrated()

        rows = self.conn.execute(
            """
            SELECT row_idx, doc_id, filename, page, section, chunk_index, text, contextual_text, bbox_json
            FROM chunks
            WHERE doc_id = ? AND archived = 0
            ORDER BY page ASC, chunk_index ASC
            """,
            (doc_id,),
        ).fetchall()
        if not rows:
            return {}

        vec_by_row: dict[int, np.ndarray] = {}
        row_indices = [int(r["row_idx"]) for r in rows]
        if self._vec_enabled and self._has_vec_table():
            mode = self._vec_storage_mode()
            placeholders = ",".join("?" for _ in row_indices)
            vrows = self.conn.execute(
                f"SELECT row_idx, embedding FROM vec_chunks WHERE row_idx IN ({placeholders})",
                tuple(row_indices),
            ).fetchall()
            for vr in vrows:
                blob = vr["embedding"]
                if blob:
                    vec_by_row[int(vr["row_idx"])] = self._decode_vec_blob(blob, mode)
        else:
            embs = self._load_embeddings()
            if embs.ndim == 2 and embs.shape[0] > 0:
                for idx in row_indices:
                    if 0 <= idx < embs.shape[0]:
                        vec_by_row[idx] = np.asarray(embs[idx], dtype=np.float32).copy()

        grouped: dict[int, list[tuple[ChunkRecord, np.ndarray]]] = {}
        for r in rows:
            idx = int(r["row_idx"])
            vec = vec_by_row.get(idx)
            if vec is None:
                continue
            page = int(r["page"])
            rec = ChunkRecord(
                doc_id=str(r["doc_id"]),
                filename=str(r["filename"]),
                page=page,
                section=str(r["section"]),
                chunk_index=int(r["chunk_index"]),
                text=str(r["text"]),
                contextual_text=str(r["contextual_text"]),
                bbox_json=str(r["bbox_json"] or "") if "bbox_json" in r.keys() else "",
            )
            grouped.setdefault(page, []).append((rec, vec))
        return grouped

    def get_page_boxes(self, doc_id: str, page: int) -> list[dict[str, Any]]:
        """Return deduplicated normalized [0..1] bounding boxes stored for (doc_id, page)."""
        rows = self.conn.execute(
            """
            SELECT bbox_json
            FROM chunks
            WHERE doc_id = ? AND page = ? AND archived = 0 AND bbox_json != ''
            ORDER BY chunk_index ASC
            """,
            (doc_id, int(page)),
        ).fetchall()
        boxes: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        for row in rows:
            raw = str(row["bbox_json"] or "").strip()
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, list):
                continue
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                try:
                    sig = (
                        round(float(item["x0"]), 4),
                        round(float(item["y0"]), 4),
                        round(float(item["x1"]), 4),
                        round(float(item["y1"]), 4),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                if sig in seen:
                    continue
                seen.add(sig)
                boxes.append(item)
        return boxes

    def list_documents(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT doc_id, filename, path, page_count, chunk_count, indexed_at, version
            FROM documents
            ORDER BY filename ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def list_document_paths(self) -> dict[str, tuple[str, str]]:
        """Return mapping of normalized path string -> (doc_id, sha256)."""
        rows = self.conn.execute(
            "SELECT doc_id, path, sha256 FROM documents"
        ).fetchall()
        return {
            str(Path(r["path"]).resolve()): (str(r["doc_id"]), str(r["sha256"]))
            for r in rows
        }

    def total_chunks(self, include_archived: bool = False) -> int:
        sql = "SELECT COUNT(*) AS c FROM chunks" if include_archived else "SELECT COUNT(*) AS c FROM chunks WHERE archived = 0"
        row = self.conn.execute(sql).fetchone()
        return int(row["c"]) if row else 0

    def _load_embeddings(self) -> np.ndarray:
        if self._embeddings is not None:
            return self._embeddings
        if self._vec_enabled and self._has_vec_table():
            mode = self._vec_storage_mode()
            rows = self.conn.execute(
                "SELECT embedding FROM vec_chunks ORDER BY row_idx ASC"
            ).fetchall()
            if rows:
                vecs = [self._decode_vec_blob(r["embedding"], mode) for r in rows]
                self._embeddings = np.vstack(vecs).astype(np.float32, copy=False)
                return self._embeddings
        if self.emb_path.exists():
            arr = np.load(self.emb_path)
            self._embeddings = arr.astype(np.float32, copy=False)
        else:
            self._embeddings = np.zeros((0, 0), dtype=np.float32)
        return self._embeddings

    def _load_all_chunks(self, include_archived: bool = False) -> list[dict[str, Any]]:
        where = "" if include_archived else "WHERE archived = 0"
        rows = self.conn.execute(
            f"""
            SELECT row_idx, doc_id, filename, page, section, chunk_index, text, contextual_text,
                   archived, version, superseded_at, bbox_json
            FROM chunks
            {where}
            ORDER BY row_idx ASC
            """
        ).fetchall()
        result = [dict(r) for r in rows]
        if not include_archived:
            self._chunk_cache = {c["row_idx"]: c for c in result}
        return result

    def _ensure_bm25(self) -> None:
        if self._bm25 is not None:
            return
        chunks = self._load_all_chunks()
        if not chunks:
            self._bm25 = None
            self._bm25_corpus = []
            self._bm25_row_indices = []
            return
        corpus = [tokenize(c["contextual_text"]) for c in chunks]
        self._bm25 = BM25Okapi(corpus)
        self._bm25_corpus = [set(doc) for doc in corpus]
        self._bm25_row_indices = [int(c["row_idx"]) for c in chunks]

    def _get_chunk_by_row(self, row_idx: int) -> dict[str, Any] | None:
        if row_idx in self._chunk_cache:
            return dict(self._chunk_cache[row_idx])
        row = self.conn.execute(
            """
            SELECT row_idx, doc_id, filename, page, section, chunk_index, text, contextual_text,
                   archived, version, superseded_at, bbox_json
            FROM chunks
            WHERE row_idx = ?
            """,
            (row_idx,),
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        self._chunk_cache[row_idx] = d
        return dict(d)

    def _compact_without_docs(self, exclude_doc_ids: set[str]) -> np.ndarray:
        """Delete chunks belonging to exclude_doc_ids and renumber row_idx 0..M-1."""
        existing_emb = self._load_embeddings()
        remaining = self.conn.execute(
            """
            SELECT row_idx, doc_id, filename, page, section, chunk_index, text, contextual_text,
                   archived, version, superseded_at, bbox_json
            FROM chunks
            ORDER BY row_idx ASC
            """
        ).fetchall()
        kept_rows = [r for r in remaining if str(r["doc_id"]) not in exclude_doc_ids]
        keep_indices = [int(r["row_idx"]) for r in kept_rows]
        if existing_emb.size > 0 and keep_indices:
            kept_emb = existing_emb[keep_indices].astype(np.float32, copy=False)
        else:
            kept_emb = np.zeros((0, 0), dtype=np.float32)

        self.conn.execute("DELETE FROM chunks")
        if self._fts5_enabled:
            self.conn.execute("DELETE FROM chunks_fts")
        for new_idx, r in enumerate(kept_rows):
            self.conn.execute(
                """
                INSERT INTO chunks (
                    row_idx, doc_id, filename, page, section, chunk_index, text, contextual_text,
                    archived, version, superseded_at, bbox_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_idx,
                    r["doc_id"],
                    r["filename"],
                    r["page"],
                    r["section"],
                    r["chunk_index"],
                    r["text"],
                    r["contextual_text"],
                    int(r["archived"] or 0),
                    int(r["version"] or 1),
                    str(r["superseded_at"] or ""),
                    str(r["bbox_json"] or ""),
                ),
            )
            if self._fts5_enabled and not int(r["archived"] or 0):
                self.conn.execute(
                    "INSERT INTO chunks_fts (rowid, contextual_text) VALUES (?, ?)",
                    (new_idx, r["contextual_text"]),
                )
        return kept_emb

    def delete_documents(self, doc_ids: list[str]) -> int:
        """Delete documents and their chunks/vectors atomically."""
        targets = {d for d in doc_ids if d}
        if not targets:
            return 0

        if self._vec_enabled:
            self._ensure_vec_migrated()

        placeholders = ",".join("?" for _ in targets)
        existing_docs = self.conn.execute(
            f"SELECT doc_id FROM documents WHERE doc_id IN ({placeholders})",
            tuple(targets),
        ).fetchall()
        found_ids = {str(r["doc_id"]) for r in existing_docs}
        if not found_ids:
            return 0

        del_placeholders = ",".join("?" for _ in found_ids)
        if self._vec_enabled:
            with self.conn:
                old_rows = self.conn.execute(
                    f"SELECT row_idx FROM chunks WHERE doc_id IN ({del_placeholders})",
                    tuple(found_ids),
                ).fetchall()
                if old_rows and self._has_vec_table():
                    self.conn.executemany(
                        "DELETE FROM vec_chunks WHERE row_idx = ?",
                        [(int(r["row_idx"]),) for r in old_rows],
                    )
                if old_rows and self._has_vec_bin_table():
                    self.conn.executemany(
                        "DELETE FROM vec_chunks_bin WHERE row_idx = ?",
                        [(int(r["row_idx"]),) for r in old_rows],
                    )
                if old_rows and self._fts5_enabled:
                    self.conn.executemany(
                        "DELETE FROM chunks_fts WHERE rowid = ?",
                        [(int(r["row_idx"]),) for r in old_rows],
                    )
                self.conn.execute(
                    f"DELETE FROM chunks WHERE doc_id IN ({del_placeholders})",
                    tuple(found_ids),
                )
                self.conn.execute(
                    f"DELETE FROM document_pages WHERE doc_id IN ({del_placeholders})",
                    tuple(found_ids),
                )
                self.conn.execute(
                    f"DELETE FROM documents WHERE doc_id IN ({del_placeholders})",
                    tuple(found_ids),
                )
                if self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0:
                    self.conn.execute("DROP TABLE IF EXISTS vec_chunks")
                    self.conn.execute("DROP TABLE IF EXISTS vec_chunks_bin")
            self._invalidate_caches()
            return len(found_ids)

        with self.conn:
            kept_emb = self._compact_without_docs(found_ids)
            self.conn.execute(
                f"DELETE FROM document_pages WHERE doc_id IN ({del_placeholders})",
                tuple(found_ids),
            )
            self.conn.execute(
                f"DELETE FROM documents WHERE doc_id IN ({del_placeholders})",
                tuple(found_ids),
            )

        if kept_emb.size > 0:
            tmp_emb = self.emb_path.with_name(f".{self.emb_path.name}.{uuid.uuid4().hex[:8]}.tmp")
            try:
                with open(tmp_emb, "wb") as fh:
                    np.save(fh, kept_emb)
                os.replace(tmp_emb, self.emb_path)
            finally:
                tmp_emb.unlink(missing_ok=True)
        elif self.emb_path.exists():
            self.emb_path.unlink()

        self._invalidate_caches()
        return len(found_ids)

    def _insert_doc_chunks_and_meta(
        self,
        *,
        base_idx: int,
        meta: DocumentMeta,
        chunks: list[ChunkRecord],
        new_version: int,
        page_hashes: dict[int, str] | None,
    ) -> None:
        for offset, chunk in enumerate(chunks):
            self.conn.execute(
                """
                INSERT INTO chunks (
                    row_idx, doc_id, filename, page, section, chunk_index, text, contextual_text,
                    archived, version, superseded_at, bbox_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, '', ?)
                """,
                (
                    base_idx + offset,
                    chunk.doc_id,
                    chunk.filename,
                    chunk.page,
                    chunk.section,
                    chunk.chunk_index,
                    chunk.text,
                    chunk.contextual_text,
                    new_version,
                    str(getattr(chunk, "bbox_json", "") or ""),
                ),
            )
        if self._fts5_enabled and chunks:
            self.conn.executemany(
                "INSERT INTO chunks_fts (rowid, contextual_text) VALUES (?, ?)",
                [(base_idx + offset, c.contextual_text) for offset, c in enumerate(chunks)],
            )

        self.conn.execute(
            """
            INSERT INTO documents (
                doc_id, filename, path, sha256, page_count, chunk_count, indexed_at, version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                filename = excluded.filename,
                path = excluded.path,
                sha256 = excluded.sha256,
                page_count = excluded.page_count,
                chunk_count = excluded.chunk_count,
                indexed_at = excluded.indexed_at,
                version = excluded.version
            """,
            (
                meta.doc_id,
                meta.filename,
                meta.path,
                meta.sha256,
                meta.page_count,
                meta.chunk_count,
                meta.indexed_at,
                new_version,
            ),
        )

        if page_hashes is not None:
            self.conn.execute(
                "DELETE FROM document_pages WHERE doc_id = ?", (meta.doc_id,)
            )
            if page_hashes:
                self.conn.executemany(
                    "INSERT INTO document_pages (doc_id, page, page_sha256) VALUES (?, ?, ?)",
                    [(meta.doc_id, int(p), str(h)) for p, h in page_hashes.items()],
                )

    def upsert_document(
        self,
        meta: DocumentMeta,
        chunks: list[ChunkRecord],
        embeddings: np.ndarray,
        page_hashes: dict[int, str] | None = None,
        *,
        keep_history: bool = False,
    ) -> None:
        """Insert or replace a document's chunks; archive prior active version if keep_history=True."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) != embedding count ({len(embeddings)})"
            )

        doc_row = self.conn.execute(
            "SELECT version FROM documents WHERE doc_id = ?", (meta.doc_id,)
        ).fetchone()
        old_ver = int(doc_row["version"]) if doc_row and doc_row["version"] else 0
        old_rows = self.conn.execute(
            "SELECT row_idx FROM chunks WHERE doc_id = ? AND archived = 0", (meta.doc_id,)
        ).fetchall()
        new_version = old_ver + 1 if (keep_history and old_rows) else max(1, old_ver)
        now_iso = datetime.now(timezone.utc).isoformat()

        if self._vec_enabled:
            self._ensure_vec_migrated()
            dim = (
                int(embeddings.shape[1])
                if embeddings.ndim == 2 and embeddings.shape[0] > 0
                else 0
            )
            with self.conn:
                if old_rows:
                    if self._has_vec_table():
                        self.conn.executemany(
                            "DELETE FROM vec_chunks WHERE row_idx = ?",
                            [(int(r["row_idx"]),) for r in old_rows],
                        )
                    if self._has_vec_bin_table():
                        self.conn.executemany(
                            "DELETE FROM vec_chunks_bin WHERE row_idx = ?",
                            [(int(r["row_idx"]),) for r in old_rows],
                        )
                    if self._fts5_enabled:
                        self.conn.executemany(
                            "DELETE FROM chunks_fts WHERE rowid = ?",
                            [(int(r["row_idx"]),) for r in old_rows],
                        )
                    if keep_history:
                        self.conn.execute(
                            "UPDATE chunks SET archived = 1, superseded_at = ? WHERE doc_id = ? AND archived = 0",
                            (now_iso, meta.doc_id),
                        )
                    else:
                        self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (meta.doc_id,))

                row = self.conn.execute(
                    "SELECT COALESCE(MAX(row_idx), -1) AS m FROM chunks"
                ).fetchone()
                base_idx = int(row["m"]) + 1

                if dim > 0 and chunks:
                    self._ensure_vec_table(dim)
                    vec_mode = self._vec_storage_mode()
                    if vec_mode == "int8":
                        vec_rows = [
                            (base_idx + offset, self._serialize_vec_int8(embeddings[offset]))
                            for offset in range(len(chunks))
                        ]
                        self.conn.executemany(
                            "INSERT INTO vec_chunks (row_idx, embedding) VALUES (?, vec_int8(?))",
                            vec_rows,
                        )
                    else:
                        vec_rows = [
                            (base_idx + offset, self._serialize_vec(embeddings[offset]))
                            for offset in range(len(chunks))
                        ]
                        self.conn.executemany(
                            "INSERT INTO vec_chunks (row_idx, embedding) VALUES (?, ?)",
                            vec_rows,
                        )
                    if dim % 8 == 0 and self._ensure_vec_bin_table(dim):
                        bin_rows = [
                            (base_idx + offset, self._pack_vec_binary(embeddings[offset]))
                            for offset in range(len(chunks))
                        ]
                        self.conn.executemany(
                            "INSERT INTO vec_chunks_bin (row_idx, embedding) VALUES (?, vec_bit(?))",
                            bin_rows,
                        )

                self._insert_doc_chunks_and_meta(
                    base_idx=base_idx,
                    meta=meta,
                    chunks=chunks,
                    new_version=new_version,
                    page_hashes=page_hashes,
                )

            self._invalidate_caches()
            return

        existing_emb = self._load_embeddings()
        with self.conn:
            if old_rows:
                if keep_history:
                    if self._fts5_enabled:
                        self.conn.executemany(
                            "DELETE FROM chunks_fts WHERE rowid = ?",
                            [(int(r["row_idx"]),) for r in old_rows],
                        )
                    self.conn.execute(
                        "UPDATE chunks SET archived = 1, superseded_at = ? WHERE doc_id = ? AND archived = 0",
                        (now_iso, meta.doc_id),
                    )
                else:
                    existing_emb = self._compact_without_docs({meta.doc_id})

            row = self.conn.execute(
                "SELECT COALESCE(MAX(row_idx), -1) AS m FROM chunks"
            ).fetchone()
            base_idx = int(row["m"]) + 1
            if existing_emb.size > 0 and existing_emb.shape[0] != base_idx:
                if existing_emb.shape[0] > base_idx:
                    existing_emb = existing_emb[:base_idx]
                else:
                    base_idx = int(existing_emb.shape[0])

            self._insert_doc_chunks_and_meta(
                base_idx=base_idx,
                meta=meta,
                chunks=chunks,
                new_version=new_version,
                page_hashes=page_hashes,
            )

        if embeddings.size > 0:
            if existing_emb.size > 0:
                merged = np.vstack([existing_emb, embeddings]).astype(np.float32)
            else:
                merged = embeddings.astype(np.float32)
        else:
            merged = existing_emb

        if merged.size > 0:
            tmp_emb = self.emb_path.with_name(f".{self.emb_path.name}.{uuid.uuid4().hex[:8]}.tmp")
            try:
                with open(tmp_emb, "wb") as fh:
                    np.save(fh, merged)
                os.replace(tmp_emb, self.emb_path)
            finally:
                tmp_emb.unlink(missing_ok=True)
        elif self.emb_path.exists():
            self.emb_path.unlink()
        self._invalidate_caches()

    def dense_search(self, query_vec: np.ndarray, top_k: int) -> list[dict[str, Any]]:
        """Cosine similarity search via sqlite-vec (fallback to L2-normalized NumPy)."""
        if top_k <= 0:
            return []

        if self._vec_enabled:
            self._ensure_vec_migrated()
            if not self._has_vec_table():
                return []
            total = self.total_chunks()
            if total == 0:
                return []
            k = min(int(top_k), total)
            vec_mode = self._vec_storage_mode()
            q_arr = np.asarray(query_vec, dtype=np.float32).reshape(-1)
            if (
                total >= self.binary_shortlist_threshold
                and self._has_vec_bin_table()
                and q_arr.size > 0
                and q_arr.size % 8 == 0
            ):
                shortlist_k = min(total, max(k * 4, 40))
                bin_rows = self.conn.execute(
                    """
                    SELECT row_idx
                    FROM vec_chunks_bin
                    WHERE embedding MATCH vec_bit(?)
                      AND k = ?
                    ORDER BY distance ASC
                    """,
                    (self._pack_vec_binary(q_arr), shortlist_k),
                ).fetchall()
                cand_ids = [int(r["row_idx"]) for r in bin_rows]
                if cand_ids:
                    q_norm = float(np.linalg.norm(q_arr))
                    q_unit = (q_arr / q_norm) if q_norm > 0.0 else q_arr
                    placeholders = ",".join("?" for _ in cand_ids)
                    vrows = self.conn.execute(
                        f"SELECT row_idx, embedding FROM vec_chunks WHERE row_idx IN ({placeholders})",
                        tuple(cand_ids),
                    ).fetchall()
                    scored_cands: list[tuple[float, dict[str, Any]]] = []
                    for vr in vrows:
                        ridx = int(vr["row_idx"])
                        chunk = self._get_chunk_by_row(ridx)
                        if chunk is None or chunk.get("archived"):
                            continue
                        cand_vec = self._decode_vec_blob(vr["embedding"], vec_mode)
                        cnorm = float(np.linalg.norm(cand_vec))
                        if cnorm > 0.0:
                            cand_vec = cand_vec / cnorm
                        cos_sim = float(np.dot(q_unit, cand_vec))
                        scored_cands.append((cos_sim, chunk))
                    scored_cands.sort(key=lambda pair: pair[0], reverse=True)
                    results: list[dict[str, Any]] = []
                    for rank, (cos_sim, chunk) in enumerate(scored_cands[:k], start=1):
                        chunk["dense_score"] = cos_sim
                        chunk["dense_rank"] = rank
                        results.append(chunk)
                    return results

            if vec_mode == "int8":
                q_bytes = self._serialize_vec_int8(query_vec)
                rows = self.conn.execute(
                    """
                    SELECT row_idx, distance
                    FROM vec_chunks
                    WHERE embedding MATCH vec_int8(?)
                      AND k = ?
                    ORDER BY distance ASC
                    """,
                    (q_bytes, k),
                ).fetchall()
            else:
                q_bytes = self._serialize_vec(query_vec)
                rows = self.conn.execute(
                    """
                    SELECT row_idx, distance
                    FROM vec_chunks
                    WHERE embedding MATCH ?
                      AND k = ?
                    ORDER BY distance ASC
                    """,
                    (q_bytes, k),
                ).fetchall()
            results: list[dict[str, Any]] = []
            for rank, row in enumerate(rows, start=1):
                chunk = self._get_chunk_by_row(int(row["row_idx"]))
                if chunk is None or chunk.get("archived"):
                    continue
                chunk["dense_score"] = float(1.0 - float(row["distance"]))
                chunk["dense_rank"] = rank
                results.append(chunk)
            return results

        emb = self._load_embeddings()
        if emb.size == 0:
            return []

        scores = emb @ query_vec.astype(np.float32, copy=False)
        top_indices = np.argsort(-scores)
        results = []
        for idx in top_indices:
            chunk = self._get_chunk_by_row(int(idx))
            if chunk is None or int(chunk.get("archived") or 0):
                continue
            chunk["dense_score"] = float(scores[idx])
            chunk["dense_rank"] = len(results) + 1
            results.append(chunk)
            if len(results) >= top_k:
                break
        return results

    def bm25_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Keyword BM25 search via disk-backed SQLite FTS5 (fallback to BM25Okapi)."""
        if top_k <= 0:
            return []

        if self._fts5_enabled:
            self._ensure_fts_synced()
            terms = list(dict.fromkeys(_TOKEN_RE.findall(query.lower()) + tokenize(query)))[:48]
            if not terms:
                return []
            match_expr = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
            try:
                rows = self.conn.execute(
                    """
                    SELECT rowid AS row_idx, bm25(chunks_fts) AS rank_score
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ?
                    ORDER BY rank_score ASC
                    LIMIT ?
                    """,
                    (match_expr, int(top_k)),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            results: list[dict[str, Any]] = []
            for rank, row in enumerate(rows, start=1):
                chunk = self._get_chunk_by_row(int(row["row_idx"]))
                if chunk is None or chunk.get("archived"):
                    continue
                chunk["bm25_score"] = max(1e-6, -float(row["rank_score"]))
                chunk["bm25_rank"] = rank
                results.append(chunk)
            return results

        self._ensure_bm25()
        if self._bm25 is None or top_k <= 0:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        if len(self._bm25_corpus) <= 2:
            # Robertson-Sparck-Jones IDF collapses to <= 0 when N <= 2; use token overlap
            q_set = set(q_tokens)
            scores = np.asarray(
                [len(q_set & doc_set) / len(q_set) for doc_set in self._bm25_corpus],
                dtype=np.float64,
            )
        else:
            scores = self._bm25.get_scores(q_tokens)
        top_positions = np.argsort(-scores)[:top_k]
        results: list[dict[str, Any]] = []
        for rank, pos in enumerate(top_positions, start=1):
            score = float(scores[pos])
            if score <= 0.0:
                continue
            row_idx = self._bm25_row_indices[int(pos)]
            chunk = self._get_chunk_by_row(row_idx)
            if chunk is None:
                continue
            chunk["bm25_score"] = score
            chunk["bm25_rank"] = rank
            results.append(chunk)
        return results

    def get_chunks_for_documents(
        self,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return active non-archived chunks ordered by file/page, optionally scoped to doc_ids."""
        if doc_ids is not None:
            wanted = [str(d).strip() for d in doc_ids if str(d).strip()]
            if not wanted:
                return []
            placeholders = ", ".join("?" for _ in wanted)
            rows = self.conn.execute(
                f"""
                SELECT row_idx, doc_id, filename, page, section, chunk_index, text, contextual_text, bbox_json
                FROM chunks
                WHERE archived = 0 AND doc_id IN ({placeholders})
                ORDER BY filename ASC, page ASC, chunk_index ASC
                """,
                tuple(wanted),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT row_idx, doc_id, filename, page, section, chunk_index, text, contextual_text, bbox_json
                FROM chunks
                WHERE archived = 0
                ORDER BY filename ASC, page ASC, chunk_index ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def hybrid_search(
        self,
        query: str,
        query_vec: np.ndarray,
        dense_top_k: int = 25,
        bm25_top_k: int = 25,
        rrf_top_k: int = 25,
        rrf_k: int = 60,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Fuse dense vector and BM25 rankings using Reciprocal Rank Fusion (RRF)."""
        if doc_ids is not None:
            wanted = {str(d).strip() for d in doc_ids if str(d).strip()}
            if not wanted:
                return []
        else:
            wanted = set()
        d_k = max(dense_top_k * 4, 40) if wanted else dense_top_k
        b_k = max(bm25_top_k * 4, 40) if wanted else bm25_top_k
        dense_hits = self.dense_search(query_vec, d_k)
        bm25_hits = self.bm25_search(query, b_k)
        if wanted:
            dense_hits = [h for h in dense_hits if h.get("doc_id") in wanted][:dense_top_k]
            bm25_hits = [h for h in bm25_hits if h.get("doc_id") in wanted][:bm25_top_k]

        fused: dict[int, dict[str, Any]] = {}
        for hit in dense_hits:
            ridx = int(hit["row_idx"])
            entry = fused.setdefault(ridx, dict(hit))
            entry["dense_rank"] = hit["dense_rank"]
            entry["dense_score"] = hit["dense_score"]
            entry["rrf_score"] = entry.get("rrf_score", 0.0) + 1.0 / (rrf_k + hit["dense_rank"])

        for hit in bm25_hits:
            ridx = int(hit["row_idx"])
            entry = fused.setdefault(ridx, dict(hit))
            entry["bm25_rank"] = hit["bm25_rank"]
            entry["bm25_score"] = hit["bm25_score"]
            entry["rrf_score"] = entry.get("rrf_score", 0.0) + 1.0 / (rrf_k + hit["bm25_rank"])

        ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
        return ranked[:rrf_top_k]

    def read_surrounding_context(
        self,
        doc_id: str,
        chunk_index: int,
        window: int = 2,
    ) -> list[dict[str, Any]]:
        """Fetch neighboring chunks around a hit to recover split tables or sections."""
        low = max(0, chunk_index - max(0, window))
        high = chunk_index + max(0, window)
        rows = self.conn.execute(
            """
            SELECT row_idx, doc_id, filename, page, section, chunk_index, text, contextual_text, bbox_json
            FROM chunks
            WHERE doc_id = ? AND archived = 0 AND chunk_index BETWEEN ? AND ?
            ORDER BY chunk_index ASC
            """,
            (doc_id, low, high),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_document_history(self, doc_id: str) -> dict[str, Any]:
        """Return current document version plus archived superseded chunks for audit/history."""
        doc_row = self.conn.execute(
            "SELECT doc_id, filename, path, version, indexed_at FROM documents WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
        arch_rows = self.conn.execute(
            """
            SELECT row_idx, doc_id, filename, page, section, chunk_index, text,
                   version, superseded_at
            FROM chunks
            WHERE doc_id = ? AND archived = 1
            ORDER BY version DESC, chunk_index ASC
            """,
            (doc_id,),
        ).fetchall()
        return {
            "doc_id": doc_id,
            "filename": str(doc_row["filename"]) if doc_row else None,
            "current_version": int(doc_row["version"]) if doc_row and doc_row["version"] else None,
            "indexed_at": str(doc_row["indexed_at"]) if doc_row else None,
            "archived_chunks": [dict(r) for r in arch_rows],
        }

    def exact_text_search(
        self,
        pattern: str,
        max_results: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Case-insensitive regex/substring search across raw chunk text (ReDoS-guarded)."""
        cleaned = (pattern or "").strip()
        if not cleaned:
            return []
        # Reject overly long patterns or nested quantifiers / backreferences prone to catastrophic backtracking
        unsafe_regex = (
            len(cleaned) > 200
            or bool(re.search(r"\([^)]*[+*][^)]*\)\s*[+*{]", cleaned))
            or bool(re.search(r"\\[1-9]", cleaned))
        )
        if unsafe_regex:
            compiled = re.compile(re.escape(cleaned[:200]), re.IGNORECASE)
        else:
            try:
                compiled = re.compile(cleaned, re.IGNORECASE)
            except re.error:
                compiled = re.compile(re.escape(cleaned), re.IGNORECASE)

        if doc_ids is not None:
            wanted = {str(d).strip() for d in doc_ids if str(d).strip()}
            if not wanted:
                return []
        else:
            wanted = set()
        chunks = self._load_all_chunks()
        matches: list[dict[str, Any]] = []
        for c in chunks:
            if wanted and c.get("doc_id") not in wanted:
                continue
            if compiled.search(c["text"]) or compiled.search(c["contextual_text"]):
                matches.append(dict(c))
                if len(matches) >= max_results:
                    break
        return matches
