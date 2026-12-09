import sqlite3
import json
import os

from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing


# Store the database alongside this Python file.
DB_PATH = Path(
    os.getenv(
        "RESEARCH_HISTORY_DB",
        str(Path(__file__).resolve().parent / "research_history.db")
    )
)


# ==========================================
# Initialize database
# ==========================================

def init_db():

    with closing(sqlite3.connect(DB_PATH)) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS research_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                context_id TEXT NOT NULL,
                task_id TEXT NOT NULL UNIQUE,
                request TEXT NOT NULL,
                research_output TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_context_id
            ON research_history(context_id)
        """)

        conn.commit()


# ==========================================
# Save research output
# ==========================================

def save_research(
    context_id: str,
    task_id: str,
    request: str,
    research_output: dict
):

    init_db()

    with closing(sqlite3.connect(DB_PATH)) as conn:

        conn.execute("""
            INSERT INTO research_history (
                context_id,
                task_id,
                request,
                research_output,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)

            ON CONFLICT(task_id) DO NOTHING

        """, (
            context_id,
            task_id,
            request,
            json.dumps(
                research_output,
                ensure_ascii=False
            ),
            datetime.now(timezone.utc).isoformat()
        ))

        conn.commit()


# ==========================================
# Retrieve previous research
# ==========================================

def get_research_history(
    context_id: str
) -> list[dict]:

    init_db()

    with closing(sqlite3.connect(DB_PATH)) as conn:

        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT *
            FROM research_history
            WHERE context_id = ?
            ORDER BY id ASC
        """, (context_id,)).fetchall()

        history = []

        for row in rows:

            history.append({
                "context_id": row["context_id"],
                "task_id": row["task_id"],
                "request": row["request"],
                "research_output": json.loads(
                    row["research_output"]
                ),
                "created_at": row["created_at"]
            })

        return history