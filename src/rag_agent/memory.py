"""Persistent SQLite user memory store for general-purpose assistant context."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MEMORY_CATEGORIES: tuple[str, ...] = (
    "profile",
    "preferences",
    "stack",
    "project",
    "general",
)


def _normalize_category(category: str | None) -> str:
    raw = (category or "general").strip().lower()
    return raw if raw in MEMORY_CATEGORIES else "general"


class MemoryStore:
    """Stores editable cross-session user preferences, role, stack, and project context."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA busy_timeout = 5000")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                memory_id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                key TEXT NOT NULL,
                content TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_memories_enabled_updated
            ON memories (enabled, updated_at DESC);
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "memory_id": str(row["memory_id"]),
            "category": str(row["category"]),
            "key": str(row["key"]),
            "content": str(row["content"]),
            "enabled": bool(row["enabled"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    def list_memories(self, enabled_only: bool = False) -> list[dict[str, Any]]:
        if enabled_only:
            rows = self.conn.execute(
                """
                SELECT memory_id, category, key, content, enabled, created_at, updated_at
                FROM memories
                WHERE enabled = 1
                ORDER BY updated_at DESC
                """
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT memory_id, category, key, content, enabled, created_at, updated_at
                FROM memories
                ORDER BY updated_at DESC
                """
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def add_memory(
        self,
        content: str,
        *,
        category: str = "general",
        key: str = "",
        enabled: bool = True,
    ) -> dict[str, Any]:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Memory content must be non-empty.")

        norm_cat = _normalize_category(category)
        norm_key = key.strip()
        now = datetime.now(timezone.utc).isoformat()

        existing = None
        if norm_key:
            existing = self.conn.execute(
                "SELECT memory_id FROM memories WHERE category = ? AND lower(key) = lower(?)",
                (norm_cat, norm_key),
            ).fetchone()

        if existing:
            memory_id = str(existing["memory_id"])
            with self.conn:
                self.conn.execute(
                    """
                    UPDATE memories
                    SET key = ?, content = ?, enabled = ?, updated_at = ?
                    WHERE memory_id = ?
                    """,
                    (norm_key, cleaned, int(bool(enabled)), now, memory_id),
                )
        else:
            memory_id = uuid.uuid4().hex[:12]
            with self.conn:
                self.conn.execute(
                    """
                    INSERT INTO memories (
                        memory_id, category, key, content, enabled, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        norm_cat,
                        norm_key,
                        cleaned,
                        int(bool(enabled)),
                        now,
                        now,
                    ),
                )

        row = self.conn.execute(
            "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        return self._row_to_dict(row)

    def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        category: str | None = None,
        key: str | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if not row:
            return None

        new_cat = _normalize_category(category) if category is not None else str(row["category"])
        new_key = key.strip() if key is not None else str(row["key"])
        if content is not None:
            new_content = content.strip()
            if not new_content:
                raise ValueError("Memory content must be non-empty.")
        else:
            new_content = str(row["content"])
        new_enabled = int(bool(enabled)) if enabled is not None else int(row["enabled"])
        now = datetime.now(timezone.utc).isoformat()

        with self.conn:
            self.conn.execute(
                """
                UPDATE memories
                SET category = ?, key = ?, content = ?, enabled = ?, updated_at = ?
                WHERE memory_id = ?
                """,
                (new_cat, new_key, new_content, new_enabled, now, memory_id),
            )

        updated = self.conn.execute(
            "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        return self._row_to_dict(updated)

    def delete_memory(self, memory_id: str) -> bool:
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM memories WHERE memory_id = ?", (memory_id,)
            )
        return cur.rowcount > 0

    def format_for_prompt(self, max_chars: int = 1600) -> str:
        items = self.list_memories(enabled_only=True)
        if not items:
            return ""
        lines = [
            "Persistent User Memory (preferences and recurring user context; follow unless overridden):"
        ]
        used = len(lines[0])
        for item in items:
            label = f"[{item['category']}" + (f": {item['key']}]" if item["key"] else "]")
            line = f"- {label} {item['content']}"
            if used + len(line) + 1 > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)
