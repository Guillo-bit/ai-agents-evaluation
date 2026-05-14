import hashlib
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "hotel_feedback.sqlite"
PROMPT_VERSION = "v1.0"


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_connection() -> sqlite3.Connection:
    ensure_data_dir()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL CHECK (source_type IN ('WEB', 'SURVEY')),
            hash TEXT NOT NULL UNIQUE
        );

        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL UNIQUE,
            sentiment TEXT,
            topic TEXT,
            confidence REAL,
            inconsistency_flag INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL CHECK (status IN ('SUCCESS', 'FAILED')),
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id)
        );

        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            latency_ms INTEGER,
            status TEXT NOT NULL,
            prompt_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS survey_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL UNIQUE,
            nps REAL,
            csat REAL,
            llegada REAL,
            ces REAL,
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id)
        );
        """
    )
    conn.commit()


def hard_reset_database(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP TABLE IF EXISTS survey_metrics;
        DROP TABLE IF EXISTS processed_analysis;
        DROP TABLE IF EXISTS unified_feedback;
        DROP TABLE IF EXISTS logs;
        """
    )
    conn.commit()
    initialize_database(conn)


def log_event(
    conn: sqlite3.Connection,
    event: str,
    status: str,
    latency_ms: int | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> None:
    timestamp = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        """
        INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
        VALUES (?, ?, ?, ?, ?)
        """,
        (event, timestamp, latency_ms, status, prompt_version),
    )
    conn.commit()
    logging.info(
        "LOG event=%s status=%s latency_ms=%s prompt_version=%s",
        event,
        status,
        latency_ms,
        prompt_version,
    )


def compute_hash(text: str, date_value: str) -> str:
    base = f"{text.strip()}{date_value.strip()}"
    return hashlib.md5(base.encode("utf-8")).hexdigest()


def _normalize_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def insert_unified_feedback(
    conn: sqlite3.Connection, records: list[dict[str, Any]]
) -> dict[str, int]:
    inserted = 0
    duplicates = 0

    for record in records:
        text = str(record.get("text", "")).strip()
        date_value = str(record.get("date", "")).strip()
        if not text or not date_value:
            continue

        row_hash = compute_hash(text, date_value)
        rating = _normalize_float(record.get("rating"))
        source_name = str(record.get("source_name", "Sin fuente")).strip() or "Sin fuente"
        source_type = str(record.get("source_type", "")).strip().upper()
        if source_type not in {"WEB", "SURVEY"}:
            continue

        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO unified_feedback
            (text, rating, date, source_name, source_type, hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (text, rating, date_value, source_name, source_type, row_hash),
        )
        if cursor.rowcount == 0:
            duplicates += 1
        else:
            inserted += 1

        row_id = conn.execute(
            "SELECT id FROM unified_feedback WHERE hash = ?",
            (row_hash,),
        ).fetchone()["id"]

        if source_type == "SURVEY":
            conn.execute(
                """
                INSERT INTO survey_metrics (unified_id, nps, csat, llegada, ces)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(unified_id) DO UPDATE SET
                    nps=excluded.nps,
                    csat=excluded.csat,
                    llegada=excluded.llegada,
                    ces=excluded.ces
                """,
                (
                    row_id,
                    _normalize_float(record.get("nps")),
                    _normalize_float(record.get("csat")),
                    _normalize_float(record.get("llegada")),
                    _normalize_float(record.get("ces")),
                ),
            )

    conn.commit()
    return {"inserted": inserted, "duplicates": duplicates}


def fetch_pending_feedback(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    rows = conn.execute(
        """
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        WHERE pa.unified_id IS NULL OR pa.status = 'FAILED'
        ORDER BY uf.date ASC, uf.id ASC
        """
    ).fetchall()
    return rows


def persist_analysis_batch(conn: sqlite3.Connection, results: list[dict[str, Any]]) -> None:
    for item in results:
        conn.execute(
            """
            INSERT INTO processed_analysis
            (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(unified_id) DO UPDATE SET
                sentiment=excluded.sentiment,
                topic=excluded.topic,
                confidence=excluded.confidence,
                inconsistency_flag=excluded.inconsistency_flag,
                status=excluded.status
            """,
            (
                item["unified_id"],
                item.get("sentiment"),
                item.get("topic"),
                item.get("confidence"),
                int(item.get("inconsistency_flag", 0)),
                item["status"],
            ),
        )
    conn.commit()


def fetch_unified_with_analysis(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    rows = conn.execute(
        """
        SELECT
            uf.id,
            uf.text,
            uf.rating,
            uf.date,
            uf.source_name,
            uf.source_type,
            pa.sentiment,
            pa.topic,
            pa.confidence,
            pa.inconsistency_flag,
            pa.status,
            sm.nps,
            sm.csat,
            sm.llegada,
            sm.ces
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        LEFT JOIN survey_metrics sm ON sm.unified_id = uf.id
        ORDER BY uf.date ASC, uf.id ASC
        """
    ).fetchall()
    return rows


def count_rows(conn: sqlite3.Connection, table_name: str) -> int:
    return conn.execute(f"SELECT COUNT(*) AS c FROM {table_name}").fetchone()["c"]


def fetch_logs(conn: sqlite3.Connection, limit: int = 200) -> list[sqlite3.Row]:
    rows = conn.execute(
        """
        SELECT id, event, timestamp, latency_ms, status, prompt_version
        FROM logs
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return rows
