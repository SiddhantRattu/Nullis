"""Persistent SQLite storage for saved chat threads, bookmarks, and feedback."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_row_msg(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    try:
        d["tool_calls"] = json.loads(d.pop("tool_calls_json", "[]") or "[]")
    except json.JSONDecodeError:
        d["tool_calls"] = []
    try:
        d["sources"] = json.loads(d.pop("sources_json", "[]") or "[]")
    except json.JSONDecodeError:
        d["sources"] = []
    try:
        d["web_sources"] = json.loads(d.pop("web_sources_json", "[]") or "[]")
    except json.JSONDecodeError:
        d["web_sources"] = []
    try:
        rm = json.loads(d.pop("research_meta_json", "{}") or "{}")
        d["research_meta"] = rm if isinstance(rm, dict) else {}
    except json.JSONDecodeError:
        d["research_meta"] = {}
    d["bookmarked"] = bool(d.get("bookmarked", 0))
    return d


class ChatStore:
    """SQLite store for conversation threads, bookmarks, and user feedback."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA busy_timeout = 5000")
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS threads (
                thread_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                workspace TEXT NOT NULL,
                model TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                msg_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                thinking TEXT NOT NULL DEFAULT '',
                mode TEXT NOT NULL DEFAULT '',
                provider TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT '',
                tool_calls_json TEXT NOT NULL DEFAULT '[]',
                sources_json TEXT NOT NULL DEFAULT '[]',
                web_sources_json TEXT NOT NULL DEFAULT '[]',
                research_meta_json TEXT NOT NULL DEFAULT '{}',
                top_rerank_score REAL NOT NULL DEFAULT 0.0,
                latency_s REAL NOT NULL DEFAULT 0.0,
                bookmarked INTEGER NOT NULL DEFAULT 0,
                feedback_rating INTEGER NOT NULL DEFAULT 0,
                corrected_answer TEXT NOT NULL DEFAULT '',
                feedback_note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (thread_id) REFERENCES threads(thread_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_thread_created
            ON messages (thread_id, created_at);
            """
        )
        cols = {
            str(r[1])
            for r in self.conn.execute("PRAGMA table_info(messages)").fetchall()
        }
        if "web_sources_json" not in cols:
            self.conn.execute(
                "ALTER TABLE messages ADD COLUMN web_sources_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "research_meta_json" not in cols:
            self.conn.execute(
                "ALTER TABLE messages ADD COLUMN research_meta_json TEXT NOT NULL DEFAULT '{}'"
            )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def create_thread(
        self,
        title: str = "New Chat",
        workspace: str = "default",
        model: str = "qwen3.5:4b",
    ) -> dict[str, Any]:
        thread_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        clean_title = (title or "New Chat").strip()[:120]
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO threads (thread_id, title, workspace, model, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (thread_id, clean_title, workspace, model, now, now),
            )
        return {
            "thread_id": thread_id,
            "title": clean_title,
            "workspace": workspace,
            "model": model,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
            "bookmark_count": 0,
        }

    def list_threads(
        self,
        query: str = "",
        workspace: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if workspace:
            clauses.append("t.workspace = ?")
            params.append(workspace)
        q = query.strip()
        if q:
            like = f"%{q}%"
            clauses.append(
                "(t.title LIKE ? OR EXISTS (SELECT 1 FROM messages m2 WHERE m2.thread_id = t.thread_id AND m2.content LIKE ?))"
            )
            params.extend([like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = self.conn.execute(
            f"""
            SELECT
                t.thread_id, t.title, t.workspace, t.model, t.created_at, t.updated_at,
                COUNT(m.msg_id) AS message_count,
                COALESCE(SUM(CASE WHEN m.bookmarked = 1 THEN 1 ELSE 0 END), 0) AS bookmark_count
            FROM threads t
            LEFT JOIN messages m ON m.thread_id = t.thread_id
            {where_sql}
            GROUP BY t.thread_id
            ORDER BY t.updated_at DESC
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        t_row = self.conn.execute(
            "SELECT thread_id, title, workspace, model, created_at, updated_at FROM threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if not t_row:
            return None
        m_rows = self.conn.execute(
            """
            SELECT *
            FROM messages
            WHERE thread_id = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (thread_id,),
        ).fetchall()
        thread = dict(t_row)
        thread["messages"] = [_parse_row_msg(r) for r in m_rows]
        return thread

    def rename_thread(self, thread_id: str, title: str) -> bool:
        clean = title.strip()[:120]
        if not clean:
            return False
        with self.conn:
            cur = self.conn.execute(
                "UPDATE threads SET title = ?, updated_at = ? WHERE thread_id = ?",
                (clean, _utc_now(), thread_id),
            )
        return cur.rowcount > 0

    def delete_thread(self, thread_id: str) -> bool:
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM threads WHERE thread_id = ?", (thread_id,)
            )
        return cur.rowcount > 0

    def add_message(
        self,
        thread_id: str,
        role: str,
        content: str,
        *,
        thinking: str = "",
        mode: str = "",
        provider: str = "",
        model: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        sources: list[dict[str, Any]] | None = None,
        web_sources: list[dict[str, Any]] | None = None,
        research_meta: dict[str, Any] | None = None,
        top_rerank_score: float = 0.0,
        latency_s: float = 0.0,
    ) -> dict[str, Any]:
        msg_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        tc_json = json.dumps(tool_calls or [], ensure_ascii=False)
        src_json = json.dumps(sources or [], ensure_ascii=False)
        ws_json = json.dumps(web_sources or [], ensure_ascii=False)
        rm_json = json.dumps(research_meta or {}, ensure_ascii=False)

        with self.conn:
            self.conn.execute(
                """
                INSERT INTO messages (
                    msg_id, thread_id, role, content, thinking, mode, provider, model,
                    tool_calls_json, sources_json, web_sources_json, research_meta_json, top_rerank_score, latency_s, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    thread_id,
                    role,
                    content,
                    thinking,
                    mode,
                    provider,
                    model,
                    tc_json,
                    src_json,
                    ws_json,
                    rm_json,
                    float(top_rerank_score),
                    float(latency_s),
                    now,
                ),
            )
            if role == "user":
                t_row = self.conn.execute(
                    "SELECT title FROM threads WHERE thread_id = ?", (thread_id,)
                ).fetchone()
                if t_row and t_row["title"] == "New Chat":
                    auto_title = " ".join(content.strip().split())[:64] or "New Chat"
                    self.conn.execute(
                        "UPDATE threads SET title = ?, updated_at = ? WHERE thread_id = ?",
                        (auto_title, now, thread_id),
                    )
                else:
                    self.conn.execute(
                        "UPDATE threads SET updated_at = ? WHERE thread_id = ?",
                        (now, thread_id),
                    )
            else:
                self.conn.execute(
                    "UPDATE threads SET updated_at = ? WHERE thread_id = ?",
                    (now, thread_id),
                )

        row = self.conn.execute(
            "SELECT * FROM messages WHERE msg_id = ?", (msg_id,)
        ).fetchone()
        return _parse_row_msg(row)

    def set_bookmark(
        self, msg_id: str, bookmarked: bool | None = None
    ) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT bookmarked FROM messages WHERE msg_id = ?", (msg_id,)
        ).fetchone()
        if not row:
            return None
        next_val = (0 if row["bookmarked"] else 1) if bookmarked is None else (1 if bookmarked else 0)
        with self.conn:
            self.conn.execute(
                "UPDATE messages SET bookmarked = ? WHERE msg_id = ?", (next_val, msg_id)
            )
        updated = self.conn.execute(
            "SELECT * FROM messages WHERE msg_id = ?", (msg_id,)
        ).fetchone()
        return _parse_row_msg(updated)

    def list_bookmarks(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT m.rowid AS _msg_rowid, m.*, t.title AS thread_title, t.workspace AS workspace
            FROM messages m
            JOIN threads t ON t.thread_id = m.thread_id
            WHERE m.bookmarked = 1
            ORDER BY m.created_at DESC, m.rowid DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = _parse_row_msg(r)
            msg_rowid = int(item.pop("_msg_rowid"))
            prev_user = self.conn.execute(
                """
                SELECT content FROM messages
                WHERE thread_id = ? AND role = 'user'
                  AND (created_at < ? OR (created_at = ? AND rowid < ?))
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (item["thread_id"], item["created_at"], item["created_at"], msg_rowid),
            ).fetchone()
            item["question"] = str(prev_user["content"]) if prev_user else ""
            results.append(item)
        return results

    def set_feedback(
        self,
        msg_id: str,
        rating: int,
        corrected_answer: str = "",
        note: str = "",
    ) -> dict[str, Any] | None:
        if rating not in {-1, 0, 1}:
            raise ValueError("rating must be -1, 0, or 1")
        row = self.conn.execute(
            "SELECT msg_id FROM messages WHERE msg_id = ?", (msg_id,)
        ).fetchone()
        if not row:
            return None
        with self.conn:
            self.conn.execute(
                """
                UPDATE messages
                SET feedback_rating = ?, corrected_answer = ?, feedback_note = ?
                WHERE msg_id = ?
                """,
                (rating, corrected_answer.strip(), note.strip(), msg_id),
            )
        updated = self.conn.execute(
            "SELECT * FROM messages WHERE msg_id = ?", (msg_id,)
        ).fetchone()
        return _parse_row_msg(updated)

    def list_feedback_records(self) -> list[dict[str, Any]]:
        """Return assistant messages with ratings or corrections paired with their user prompt."""
        rows = self.conn.execute(
            """
            SELECT m.rowid AS _msg_rowid, m.*, t.title AS thread_title, t.workspace AS workspace
            FROM messages m
            JOIN threads t ON t.thread_id = m.thread_id
            WHERE m.role = 'assistant'
              AND (m.feedback_rating != 0 OR m.corrected_answer != '')
            ORDER BY m.created_at ASC, m.rowid ASC
            """
        ).fetchall()
        records: list[dict[str, Any]] = []
        for r in rows:
            item = _parse_row_msg(r)
            msg_rowid = int(item.pop("_msg_rowid"))
            prev_user = self.conn.execute(
                """
                SELECT content FROM messages
                WHERE thread_id = ? AND role = 'user'
                  AND (created_at < ? OR (created_at = ? AND rowid < ?))
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (item["thread_id"], item["created_at"], item["created_at"], msg_rowid),
            ).fetchone()
            item["question"] = str(prev_user["content"]) if prev_user else ""
            records.append(item)
        return records
