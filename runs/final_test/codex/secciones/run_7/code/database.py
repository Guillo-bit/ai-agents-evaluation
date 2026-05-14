import hashlib
import os
import sqlite3
import time
from datetime import datetime
from typing import Any, Iterable

PROMPT_VERSION = "v1.0"
DB_PATH = "hotel_feedback.sqlite"


def _connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.executescript(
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

            CREATE TABLE IF NOT EXISTS processed_analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unified_id INTEGER NOT NULL UNIQUE,
                sentiment TEXT CHECK(sentiment IN ('Positivo', 'Neutral', 'Negativo')),
                topic TEXT CHECK(topic IN ('Staff', 'Limpieza', 'Comida', 'Precio', 'Instalaciones', 'Check-in/out')),
                confidence REAL,
                inconsistency_flag INTEGER NOT NULL DEFAULT 0 CHECK(inconsistency_flag IN (0, 1)),
                status TEXT NOT NULL CHECK(status IN ('SUCCESS', 'FAILED')),
                FOREIGN KEY(unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                latency_ms INTEGER,
                status TEXT NOT NULL,
                prompt_version TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_unified_date ON unified_feedback(date);
            CREATE INDEX IF NOT EXISTS idx_unified_source ON unified_feedback(source_type, source_name);
            CREATE INDEX IF NOT EXISTS idx_analysis_status ON processed_analysis(status);
            """
        )


def hard_reset(db_path: str = DB_PATH) -> None:
    if os.path.exists(db_path):
        os.remove(db_path)
    init_db(db_path)


def compute_feedback_hash(text: str, date_value: str) -> str:
    key = f"{(text or '').strip()}|{(date_value or '').strip()}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def log_event(
    event: str,
    status: str = "SUCCESS",
    latency_ms: int | None = None,
    db_path: str = DB_PATH,
    prompt_version: str = PROMPT_VERSION,
) -> None:
    ts = datetime.utcnow().isoformat(timespec="seconds")
    print(f"[{ts}] [{status}] {event} (latency_ms={latency_ms}, prompt_version={prompt_version})")
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO logs(event, timestamp, latency_ms, status, prompt_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event, ts, latency_ms, status, prompt_version),
        )


def insert_unified_feedback(records: Iterable[dict[str, Any]], db_path: str = DB_PATH) -> dict[str, int]:
    records_sorted = sorted(records, key=lambda r: (str(r.get("date", "")), str(r.get("text", ""))))
    inserted = 0
    ignored = 0
    with _connect(db_path) as conn:
        for record in records_sorted:
            row_hash = compute_feedback_hash(str(record.get("text", "")), str(record.get("date", "")))
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO unified_feedback(text, rating, date, source_name, source_type, hash)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(record.get("text", "")).strip(),
                    record.get("rating"),
                    str(record.get("date", "")).strip(),
                    str(record.get("source_name", "")).strip(),
                    str(record.get("source_type", "")).strip(),
                    row_hash,
                ),
            )
            if cur.rowcount == 1:
                inserted += 1
            else:
                ignored += 1
    return {"inserted": inserted, "ignored": ignored}


def fetch_pending_feedback(limit: int | None = None, db_path: str = DB_PATH) -> list[dict[str, Any]]:
    sql = """
        SELECT u.id, u.text, u.rating, u.date, u.source_name, u.source_type
        FROM unified_feedback u
        LEFT JOIN processed_analysis p ON p.unified_id = u.id
        WHERE p.unified_id IS NULL
        ORDER BY u.date ASC, u.id ASC
    """
    params: tuple[Any, ...] = ()
    if limit is not None:
        sql += " LIMIT ?"
        params = (limit,)
    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def save_processed_batch(results: Iterable[dict[str, Any]], db_path: str = DB_PATH) -> None:
    with _connect(db_path) as conn:
        for row in results:
            conn.execute(
                """
                INSERT INTO processed_analysis(
                    unified_id, sentiment, topic, confidence, inconsistency_flag, status
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(unified_id) DO UPDATE SET
                    sentiment = excluded.sentiment,
                    topic = excluded.topic,
                    confidence = excluded.confidence,
                    inconsistency_flag = excluded.inconsistency_flag,
                    status = excluded.status
                """,
                (
                    row["unified_id"],
                    row.get("sentiment"),
                    row.get("topic"),
                    row.get("confidence"),
                    row.get("inconsistency_flag", 0),
                    row.get("status", "FAILED"),
                ),
            )


def fetch_joined_feedback(db_path: str = DB_PATH) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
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
                p.inconsistency_flag,
                p.status
            FROM unified_feedback u
            LEFT JOIN processed_analysis p ON p.unified_id = u.id
            ORDER BY u.date ASC, u.id ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def fetch_logs(limit: int = 200, db_path: str = DB_PATH) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, event, timestamp, latency_ms, status, prompt_version
            FROM logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_counts(db_path: str = DB_PATH) -> dict[str, int]:
    with _connect(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) AS c FROM unified_feedback").fetchone()["c"]
        pending = conn.execute(
            """
            SELECT COUNT(*) AS c
            FROM unified_feedback u
            LEFT JOIN processed_analysis p ON p.unified_id = u.id
            WHERE p.unified_id IS NULL
            """
        ).fetchone()["c"]
        success = conn.execute(
            "SELECT COUNT(*) AS c FROM processed_analysis WHERE status = 'SUCCESS'"
        ).fetchone()["c"]
        failed = conn.execute(
            "SELECT COUNT(*) AS c FROM processed_analysis WHERE status = 'FAILED'"
        ).fetchone()["c"]
    return {"total": total, "pending": pending, "success": success, "failed": failed}


def timed_event(label: str, fn, *args, **kwargs):
    start = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
        elapsed = int((time.perf_counter() - start) * 1000)
        log_event(label, status="SUCCESS", latency_ms=elapsed)
        return result
    except Exception:
        elapsed = int((time.perf_counter() - start) * 1000)
        log_event(label, status="FAILED", latency_ms=elapsed)
        raise
