from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROMPT_VERSION = "v1.0"
DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "hotel_feedback.sqlite"


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_connection() -> sqlite3.Connection:
    ensure_data_dir()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL CHECK(source_type IN ('WEB', 'SURVEY')),
            hash TEXT NOT NULL UNIQUE
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL UNIQUE,
            sentiment TEXT,
            topic TEXT,
            confidence REAL,
            language TEXT,
            inconsistency_flag INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL CHECK(status IN ('SUCCESS', 'FAILED')),
            FOREIGN KEY(unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            latency_ms INTEGER,
            status TEXT NOT NULL,
            prompt_version TEXT NOT NULL
        );
        """
    )

    # Tabla auxiliar para métricas de encuestas sin romper el modelo unificado principal.
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS survey_metrics (
            unified_id INTEGER PRIMARY KEY,
            nps REAL,
            csat REAL,
            llegada REAL,
            ces REAL,
            FOREIGN KEY(unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
        );
        """
    )

    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_unified_date ON unified_feedback(date);"
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_unified_source_type ON unified_feedback(source_type);"
    )
    conn.commit()
    conn.close()


def hard_reset_db() -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()
    init_db()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_event(
    event: str,
    status: str = "SUCCESS",
    latency_ms: int | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> None:
    timestamp = _utc_now_iso()
    print(
        f"[{timestamp}] event='{event}' status='{status}' latency_ms='{latency_ms}' prompt_version='{prompt_version}'"
    )
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
        VALUES (?, ?, ?, ?, ?);
        """,
        (event, timestamp, latency_ms, status, prompt_version),
    )
    conn.commit()
    conn.close()


def insert_unified_feedback(records: list[dict[str, Any]]) -> tuple[int, int]:
    """
    Inserta registros en unified_feedback de forma idempotente por hash.
    Retorna (insertados, duplicados).
    """
    if not records:
        return 0, 0

    conn = get_connection()
    cur = conn.cursor()
    inserted = 0
    duplicated = 0

    for rec in records:
        cur.execute(
            """
            INSERT OR IGNORE INTO unified_feedback (text, rating, date, source_name, source_type, hash)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (
                rec["text"],
                rec.get("rating"),
                rec["date"],
                rec["source_name"],
                rec["source_type"],
                rec["hash"],
            ),
        )

        if cur.rowcount == 1:
            inserted += 1
        else:
            duplicated += 1

        if rec["source_type"] == "SURVEY":
            row = cur.execute(
                "SELECT id FROM unified_feedback WHERE hash = ?;",
                (rec["hash"],),
            ).fetchone()
            if row:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO survey_metrics (unified_id, nps, csat, llegada, ces)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (
                        int(row["id"]),
                        rec.get("nps"),
                        rec.get("csat"),
                        rec.get("llegada"),
                        rec.get("ces"),
                    ),
                )

    conn.commit()
    conn.close()
    return inserted, duplicated


def save_processed_batch(results: list[dict[str, Any]]) -> None:
    if not results:
        return

    conn = get_connection()
    cur = conn.cursor()
    for result in results:
        cur.execute(
            """
            INSERT OR REPLACE INTO processed_analysis
            (unified_id, sentiment, topic, confidence, language, inconsistency_flag, status)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                result["unified_id"],
                result.get("sentiment"),
                result.get("topic"),
                result.get("confidence"),
                result.get("language"),
                result.get("inconsistency_flag", 0),
                result["status"],
            ),
        )
    conn.commit()
    conn.close()


def get_pending_feedback() -> pd.DataFrame:
    conn = get_connection()
    query = """
    SELECT
        u.id,
        u.text,
        u.rating,
        u.date,
        u.source_name,
        u.source_type
    FROM unified_feedback u
    LEFT JOIN processed_analysis p ON p.unified_id = u.id
    WHERE p.unified_id IS NULL OR p.status = 'FAILED'
    ORDER BY DATE(u.date) ASC, u.id ASC;
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def get_unified_with_analysis() -> pd.DataFrame:
    conn = get_connection()
    query = """
    SELECT
        u.id,
        u.text,
        u.rating,
        u.date,
        u.source_name,
        u.source_type,
        p.sentiment,
        p.topic,
        p.confidence,
        p.language,
        p.inconsistency_flag,
        p.status,
        s.nps,
        s.csat,
        s.llegada,
        s.ces
    FROM unified_feedback u
    LEFT JOIN processed_analysis p ON p.unified_id = u.id
    LEFT JOIN survey_metrics s ON s.unified_id = u.id
    ORDER BY DATE(u.date) ASC, u.id ASC;
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def get_logs() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT * FROM logs ORDER BY id DESC;",
        conn,
    )
    conn.close()
    return df


def get_record_counts() -> dict[str, int]:
    conn = get_connection()
    total = conn.execute("SELECT COUNT(*) AS c FROM unified_feedback;").fetchone()["c"]
    processed = conn.execute(
        "SELECT COUNT(*) AS c FROM processed_analysis WHERE status = 'SUCCESS';"
    ).fetchone()["c"]
    failed = conn.execute(
        "SELECT COUNT(*) AS c FROM processed_analysis WHERE status = 'FAILED';"
    ).fetchone()["c"]
    conn.close()
    return {"total": int(total), "processed": int(processed), "failed": int(failed)}
