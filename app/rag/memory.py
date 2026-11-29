"""Small, persistent conversation memory backed by the app's SQLite database."""

from contextlib import closing, contextmanager
import sqlite3
from datetime import datetime, timezone

from app.core.config import get_settings

MAX_HISTORY_TURNS = 10


@contextmanager
def _connect():
    with closing(sqlite3.connect(get_settings().audit_db_path, timeout=10)) as connection, connection:
        yield connection


def init_memory() -> None:
    with _connect() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS conversation_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_conversation_memory_session_id_id "
            "ON conversation_memory(session_id, id)"
        )


def get_recent_history(session_id: str, limit: int = MAX_HISTORY_TURNS) -> list[dict[str, str]]:
    if not session_id:
        return []
    init_memory()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT role, content FROM conversation_memory "
            "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, max(0, limit) * 2),
        ).fetchall()
    return [{"role": role, "content": content} for role, content in reversed(rows)]


def save_turn(session_id: str, question: str, answer: str) -> None:
    if not session_id or not question or not answer:
        return
    init_memory()
    timestamp = datetime.now(timezone.utc).isoformat()
    with _connect() as connection:
        connection.executemany(
            "INSERT INTO conversation_memory(session_id, role, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            ((session_id, "user", question, timestamp), (session_id, "assistant", answer, timestamp)),
        )
