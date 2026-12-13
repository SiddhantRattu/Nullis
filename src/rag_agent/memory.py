"""Persistent SQLite user memory store for general-purpose assistant context."""

from __future__ import annotations

import re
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


_TRANSIENT_ROLE_WORDS = {
    "looking",
    "trying",
    "asking",
    "testing",
    "waiting",
    "learning",
    "starting",
    "hoping",
    "curious",
    "unsure",
    "confused",
    "ready",
    "working",
    "having",
    "getting",
    "seeing",
    "thinking",
    "wondering",
    "new",
    "bit",
    "little",
    "fan",
}
_STACK_TECH_HINT_RE = re.compile(
    r"\b(windows|linux|macos|mac|ubuntu|python|typescript|javascript|rust|java|c\+\+|go|"
    r"docker|rtx|gpu|cuda|ollama|vllm|vs code|pycharm|postgres|sqlite|duckdb|react|fastapi|onnx)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!;\n])\s+")
_HYPOTHETICAL_START_RE = re.compile(r"^(?:if\s+i|suppose\s+i|when\s+i|pretend\s+i|imagine\s+i)\b", re.IGNORECASE)
_QUESTION_START_RE = re.compile(
    r"^(?:do|did|does|am|is|are|can|could|should|would|will|what|why|how|where|when)\b",
    re.IGNORECASE,
)
_LOCATION_MEM_RE = re.compile(
    r"\b(?:i\s+live\s+in|i(?:'m|\s+am)\s+based\s+in)\s+([A-Za-zÀ-ÿ0-9 ,.-]{2,60})",
    re.IGNORECASE,
)
_ROLE_MEM_RE = re.compile(
    r"\b(?:i(?:'m|\s+am)\s+(?:a|an)|i\s+work\s+as\s+(?:a|an))\s+([A-Za-zÀ-ÿ0-9 ,./+-]{2,70})",
    re.IGNORECASE,
)
_PREF_MEM_RE = re.compile(
    r"\b(?:i\s+prefer|please\s+always|always\s+(?:answer|respond|reply|write|keep|use|give))\s+([^.!?\n]{4,110})",
    re.IGNORECASE,
)
_STACK_MEM_RE = re.compile(
    r"\b(?:my\s+tech\s+stack\s+is|i\s+use)\s+([^.!?\n]{3,90})",
    re.IGNORECASE,
)


def extract_durable_user_memories(user_text: str) -> list[tuple[str, str, str]]:
    """Extract conservative, durable profile/preference/stack facts from a non-question turn."""
    raw = str(user_text or "").strip()
    if not raw or "```" in raw or len(raw) > 800:
        return []

    results: list[tuple[str, str, str]] = []
    seen_keys: set[tuple[str, str]] = set()

    def _add(cat: str, key: str, content: str) -> None:
        clean = " ".join(content.split()).strip(" .,;:")[:140]
        if len(clean) < 5 or (cat, key) in seen_keys:
            return
        seen_keys.add((cat, key))
        results.append((cat, key, clean))

    for clause in _SENTENCE_SPLIT_RE.split(raw):
        c = clause.strip()
        if not c or "?" in c or _HYPOTHETICAL_START_RE.match(c) or _QUESTION_START_RE.match(c):
            continue

        loc_m = _LOCATION_MEM_RE.search(c)
        if loc_m:
            loc_val = loc_m.group(1).strip(" .,;:")
            if loc_val:
                _add("profile", "location", f"Lives in {loc_val}")

        role_m = _ROLE_MEM_RE.search(c)
        if role_m:
            role_val = role_m.group(1).strip(" .,;:")
            first_word = role_val.split()[0].lower() if role_val.split() else ""
            if role_val and first_word not in _TRANSIENT_ROLE_WORDS:
                _add("profile", "role", f"Role: {role_val}")

        pref_m = _PREF_MEM_RE.search(c)
        if pref_m:
            pref_val = pref_m.group(1).strip(" .,;:")
            if pref_val and not pref_val.lower().startswith(("to know ", "not to ")):
                _add("preferences", "style", f"Prefers {pref_val}")

        stack_m = _STACK_MEM_RE.search(c)
        if stack_m:
            stack_val = stack_m.group(1).strip(" .,;:")
            if stack_val and _STACK_TECH_HINT_RE.search(stack_val):
                _add("stack", "environment", f"Uses {stack_val}")

    return results
