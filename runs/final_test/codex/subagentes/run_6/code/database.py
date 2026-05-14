"""Persistencia en SQLite para feedback unificado y analisis procesado."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from config import DB_PATH, PROMPT_VERSION

LOGGER = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def get_connection(db_path: str | Path = DB_PATH) -> sqlite3.Connection:
    """Crea una conexion SQLite, habilita FK e inicializa el esquema."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    initialize_database(conn)
    return conn


def initialize_database(conn: sqlite3.Connection) -> None:
    """Crea las tablas requeridas si no existen."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT NOT NULL,
            source_name TEXT,
            source_type TEXT,
            hash TEXT UNIQUE NOT NULL
        );

        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL,
            sentiment TEXT,
            topic TEXT,
            confidence REAL,
            inconsistency_flag INTEGER,
            status TEXT,
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            latency_ms REAL,
            status TEXT,
            prompt_version TEXT
        );

        CREATE TABLE IF NOT EXISTS survey_metrics (
            unified_id INTEGER UNIQUE NOT NULL,
            nps REAL,
            csat REAL,
            llegada REAL,
            ces REAL,
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_unified_feedback_date
            ON unified_feedback(date);
        CREATE INDEX IF NOT EXISTS idx_processed_analysis_unified_id
            ON processed_analysis(unified_id);
        """
    )
    conn.commit()


def hard_reset_database(db_path: str | Path = DB_PATH) -> sqlite3.Connection:
    """Elimina la base SQLite si existe y recrea el esquema."""
    path = Path(db_path)
    if path.exists():
        path.unlink()
    return get_connection(path)


def compute_feedback_hash(text: Any, date: Any) -> str:
    """Calcula hash MD5 a partir de text+date."""
    raw = f"{'' if text is None else text}{'' if date is None else date}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def insert_unified_feedback(
    conn: sqlite3.Connection,
    records: Iterable[Mapping[str, Any]],
) -> dict[str, list[int]]:
    """Inserta feedback con idempotencia por hash y retorna IDs insertados/ignorados."""
    sql_insert = """
        INSERT OR IGNORE INTO unified_feedback
        (text, rating, date, source_name, source_type, hash)
        VALUES (?, ?, ?, ?, ?, ?);
    """
    sql_select_id = "SELECT id FROM unified_feedback WHERE hash = ?;"

    inserted_ids: list[int] = []
    ignored_ids: list[int] = []

    for record in records:
        text = record.get("text")
        date = record.get("date")
        hash_value = record.get("hash") or compute_feedback_hash(text, date)

        cursor = conn.execute(
            sql_insert,
            (
                text,
                record.get("rating"),
                date,
                record.get("source_name"),
                record.get("source_type"),
                hash_value,
            ),
        )

        if cursor.rowcount == 1:
            inserted_ids.append(int(cursor.lastrowid))
            continue

        existing = conn.execute(sql_select_id, (hash_value,)).fetchone()
        if existing:
            ignored_ids.append(int(existing["id"]))

    conn.commit()
    return {"insertados": inserted_ids, "ignorados": ignored_ids}


def upsert_survey_metrics(
    conn: sqlite3.Connection,
    metrics_records: Iterable[Mapping[str, Any]],
) -> int:
    """Inserta o actualiza metricas de encuestas asociadas a unified_id."""
    sql = """
        INSERT INTO survey_metrics (unified_id, nps, csat, llegada, ces)
        VALUES (:unified_id, :nps, :csat, :llegada, :ces)
        ON CONFLICT(unified_id) DO UPDATE SET
            nps = excluded.nps,
            csat = excluded.csat,
            llegada = excluded.llegada,
            ces = excluded.ces;
    """

    payload: list[dict[str, Any]] = []
    for record in metrics_records:
        payload.append(
            {
                "unified_id": record.get("unified_id"),
                "nps": record.get("nps"),
                "csat": record.get("csat"),
                "llegada": record.get("llegada"),
                "ces": record.get("ces"),
            }
        )

    if not payload:
        return 0

    conn.executemany(sql, payload)
    conn.commit()
    return len(payload)


def fetch_pending_feedback(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Obtiene feedback pendiente de analisis, ordenado por fecha ascendente."""
    query = """
        SELECT
            uf.id,
            uf.text,
            uf.rating,
            uf.date,
            uf.source_name,
            uf.source_type,
            uf.hash
        FROM unified_feedback AS uf
        LEFT JOIN processed_analysis AS pa
            ON pa.unified_id = uf.id
        WHERE pa.unified_id IS NULL
        ORDER BY uf.date ASC, uf.id ASC;
    """
    rows = conn.execute(query).fetchall()
    return [dict(row) for row in rows]


def save_processed_analysis_batch(
    conn: sqlite3.Connection,
    analysis_rows: Iterable[Mapping[str, Any]],
) -> list[int]:
    """Guarda un lote de analisis procesado y confirma la transaccion al finalizar."""
    sql = """
        INSERT INTO processed_analysis
        (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
        VALUES (?, ?, ?, ?, ?, ?);
    """

    inserted_ids: list[int] = []
    for row in analysis_rows:
        inconsistency = row.get("inconsistency_flag")
        if isinstance(inconsistency, bool):
            inconsistency = int(inconsistency)

        cursor = conn.execute(
            sql,
            (
                row.get("unified_id"),
                row.get("sentiment"),
                row.get("topic"),
                row.get("confidence"),
                inconsistency,
                row.get("status"),
            ),
        )
        inserted_ids.append(int(cursor.lastrowid))

    conn.commit()
    return inserted_ids


def log_event(
    conn: sqlite3.Connection,
    event: str,
    status: str = "INFO",
    latency_ms: float | int | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> int:
    """Registra un evento en BD y en consola."""
    timestamp = datetime.now(timezone.utc).isoformat()
    cursor = conn.execute(
        """
        INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
        VALUES (?, ?, ?, ?, ?);
        """,
        (event, timestamp, latency_ms, status, prompt_version),
    )
    conn.commit()

    level = getattr(logging, status.upper(), logging.INFO)
    LOGGER.log(
        level,
        "event=%s | status=%s | latency_ms=%s | prompt_version=%s",
        event,
        status,
        latency_ms,
        prompt_version,
    )
    return int(cursor.lastrowid)


def load_unified_feedback_df(conn: sqlite3.Connection) -> pd.DataFrame:
    """Carga unified_feedback en un DataFrame."""
    return pd.read_sql_query(
        "SELECT * FROM unified_feedback ORDER BY id ASC;",
        conn,
    )


def load_processed_analysis_df(conn: sqlite3.Connection) -> pd.DataFrame:
    """Carga processed_analysis en un DataFrame."""
    return pd.read_sql_query(
        "SELECT * FROM processed_analysis ORDER BY id ASC;",
        conn,
    )


def load_survey_metrics_df(conn: sqlite3.Connection) -> pd.DataFrame:
    """Carga survey_metrics en un DataFrame."""
    return pd.read_sql_query(
        "SELECT * FROM survey_metrics ORDER BY unified_id ASC;",
        conn,
    )
