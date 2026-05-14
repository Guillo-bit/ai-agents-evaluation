import hashlib
import sqlite3
from datetime import datetime
from typing import Any

import pandas as pd

from config import DB_PATH, PROMPT_VERSION, initialize_environment


def get_connection() -> sqlite3.Connection:
    initialize_environment()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def initialize_database() -> None:
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS unified_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                rating REAL,
                date TEXT NOT NULL,
                source_name TEXT,
                source_type TEXT NOT NULL,
                hash TEXT NOT NULL UNIQUE,
                nps REAL,
                csat REAL,
                arrival REAL,
                ces REAL
            );

            CREATE TABLE IF NOT EXISTS processed_analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unified_id INTEGER NOT NULL UNIQUE,
                sentiment TEXT,
                topic TEXT,
                confidence REAL,
                language TEXT,
                inconsistency_flag INTEGER DEFAULT 0,
                status TEXT NOT NULL,
                FOREIGN KEY(unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                latency_ms REAL,
                status TEXT NOT NULL,
                prompt_version TEXT NOT NULL
            );
            """
        )
        conn.commit()


def hard_reset_database() -> None:
    with get_connection() as conn:
        conn.executescript(
            """
            DROP TABLE IF EXISTS processed_analysis;
            DROP TABLE IF EXISTS unified_feedback;
            DROP TABLE IF EXISTS logs;
            """
        )
        conn.commit()
    initialize_database()


def _safe_date(value: Any) -> str:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return datetime.utcnow().strftime("%Y-%m-%d")
    return parsed.strftime("%Y-%m-%d")


def build_feedback_hash(text: str, date_value: Any) -> str:
    base = f"{(text or '').strip()}|{_safe_date(date_value)}"
    return hashlib.md5(base.encode("utf-8")).hexdigest()


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def log_event(event: str, status: str, latency_ms: float | None = None) -> None:
    timestamp = datetime.utcnow().isoformat(timespec="seconds")
    print(f"[{timestamp}] {status}: {event} (latency_ms={latency_ms})")
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event, timestamp, latency_ms, status, PROMPT_VERSION),
        )
        conn.commit()


def insert_unified_feedback(df: pd.DataFrame) -> dict[str, int]:
    if df.empty:
        return {"insertados": 0, "duplicados": 0, "errores": 0}

    required_cols = ["text", "rating", "date", "source_name", "source_type"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas para ingestión: {missing}")

    normalized = df.copy()
    normalized["date"] = normalized["date"].apply(_safe_date)
    normalized["text"] = normalized["text"].fillna("").astype(str).str.strip()
    normalized = normalized[normalized["text"] != ""]
    normalized = normalized.sort_values(by=["date", "source_type", "source_name"], ascending=True)

    inserted = 0
    duplicates = 0
    errors = 0

    with get_connection() as conn:
        for row in normalized.to_dict(orient="records"):
            feedback_hash = build_feedback_hash(row["text"], row["date"])
            try:
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO unified_feedback
                    (text, rating, date, source_name, source_type, hash, nps, csat, arrival, ces)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["text"],
                        _safe_float(row.get("rating")),
                        _safe_date(row["date"]),
                        str(row.get("source_name", "")),
                        str(row["source_type"]).upper(),
                        feedback_hash,
                        _safe_float(row.get("nps")),
                        _safe_float(row.get("csat")),
                        _safe_float(row.get("arrival")),
                        _safe_float(row.get("ces")),
                    ),
                )
                if cursor.rowcount == 1:
                    inserted += 1
                else:
                    duplicates += 1
            except sqlite3.DatabaseError:
                errors += 1
        conn.commit()

    log_event(
        event="Ingesta de feedback unificado completada",
        status="SUCCESS" if errors == 0 else "PARTIAL",
        latency_ms=None,
    )
    return {"insertados": inserted, "duplicados": duplicates, "errores": errors}


def fetch_pending_feedback(limit: int | None = None) -> pd.DataFrame:
    query = """
        SELECT
            uf.id,
            uf.text,
            uf.rating,
            uf.date,
            uf.source_name,
            uf.source_type,
            uf.hash,
            uf.nps,
            uf.csat,
            uf.arrival,
            uf.ces,
            pa.status AS analysis_status
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        WHERE pa.id IS NULL OR pa.status = 'FAILED'
        ORDER BY uf.date ASC, uf.id ASC
    """
    if limit is not None:
        query += f" LIMIT {int(limit)}"

    with get_connection() as conn:
        return pd.read_sql_query(query, conn)


def save_processed_batch(results: list[dict[str, Any]]) -> None:
    if not results:
        return

    with get_connection() as conn:
        for item in results:
            conn.execute(
                """
                INSERT INTO processed_analysis
                (unified_id, sentiment, topic, confidence, language, inconsistency_flag, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(unified_id) DO UPDATE SET
                    sentiment = excluded.sentiment,
                    topic = excluded.topic,
                    confidence = excluded.confidence,
                    language = excluded.language,
                    inconsistency_flag = excluded.inconsistency_flag,
                    status = excluded.status
                """,
                (
                    int(item["unified_id"]),
                    item.get("sentiment"),
                    item.get("topic"),
                    _safe_float(item.get("confidence")),
                    item.get("language"),
                    int(item.get("inconsistency_flag", 0)),
                    item.get("status", "FAILED"),
                ),
            )
        conn.commit()


def fetch_unified_with_analysis() -> pd.DataFrame:
    query = """
        SELECT
            uf.id,
            uf.text,
            uf.rating,
            uf.date,
            uf.source_name,
            uf.source_type,
            uf.hash,
            uf.nps,
            uf.csat,
            uf.arrival,
            uf.ces,
            pa.sentiment,
            pa.topic,
            pa.confidence,
            pa.language,
            pa.inconsistency_flag,
            pa.status
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        ORDER BY uf.date ASC, uf.id ASC
    """
    with get_connection() as conn:
        return pd.read_sql_query(query, conn)


def fetch_logs(limit: int = 200) -> pd.DataFrame:
    query = """
        SELECT id, event, timestamp, latency_ms, status, prompt_version
        FROM logs
        ORDER BY id DESC
        LIMIT ?
    """
    with get_connection() as conn:
        return pd.read_sql_query(query, conn, params=(limit,))
