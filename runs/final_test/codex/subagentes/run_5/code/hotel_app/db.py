"""Capa de persistencia SQLite para ingestión, análisis y trazabilidad."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from hotel_app import config


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _to_optional_str(value: Any) -> str | None:
    if _is_missing(value):
        return None
    text = str(value).strip()
    return text or None


def _to_optional_float(value: Any) -> float | None:
    if _is_missing(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_optional_int(value: Any) -> int | None:
    if _is_missing(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _to_optional_bool_int(value: Any) -> int | None:
    if _is_missing(value):
        return None

    if isinstance(value, bool):
        return int(value)

    if isinstance(value, (int, float)):
        return int(bool(value))

    text = _to_optional_str(value)
    if text is None:
        return None

    normalized = text.lower()
    if normalized in {"1", "true", "yes", "si", "y", "t"}:
        return 1
    if normalized in {"0", "false", "no", "n", "f"}:
        return 0
    return None


def _normalize_date_value(value: Any) -> str | None:
    text = _to_optional_str(value)
    if text is None:
        return None

    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return text
    return parsed.strftime("%Y-%m-%d")


def _has_any_value(*values: Any) -> bool:
    for value in values:
        if _is_missing(value):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return True
    return False


def _get_column_type(conn: sqlite3.Connection, table_name: str, column_name: str) -> str | None:
    table_rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    for row in table_rows:
        if len(row) >= 3 and str(row[1]) == column_name:
            return str(row[2]).upper()
    return None


def _ensure_survey_metrics_llegada_real(conn: sqlite3.Connection) -> None:
    column_type = _get_column_type(conn, "survey_metrics", "llegada")
    if column_type == "REAL":
        return

    if column_type is None:
        return

    conn.execute("ALTER TABLE survey_metrics RENAME TO survey_metrics_old")
    conn.execute(
        """
        CREATE TABLE survey_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL UNIQUE,
            nps REAL,
            csat REAL,
            llegada REAL,
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute(
        """
        INSERT INTO survey_metrics (id, unified_id, nps, csat, llegada)
        SELECT
            id,
            unified_id,
            nps,
            csat,
            CASE
                WHEN llegada IS NULL THEN NULL
                WHEN TRIM(CAST(llegada AS TEXT)) = '' THEN NULL
                WHEN CAST(llegada AS TEXT) LIKE '%-%' THEN NULL
                ELSE CAST(llegada AS REAL)
            END AS llegada
        FROM survey_metrics_old
        """
    )
    conn.execute("DROP TABLE survey_metrics_old")


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Crea conexión SQLite asegurando ruta de datos."""
    target = Path(db_path or config.DB_PATH)

    Path(config.DATA_DIR).mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Inicializa esquema de tablas e índices."""
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS unified_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                rating REAL,
                date TEXT,
                source_name TEXT,
                source_type TEXT,
                hash TEXT NOT NULL UNIQUE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS processed_analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unified_id INTEGER NOT NULL UNIQUE,
                sentiment TEXT,
                topic TEXT,
                confidence REAL,
                inconsistency_flag INTEGER,
                status TEXT,
                FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS survey_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unified_id INTEGER NOT NULL UNIQUE,
                nps REAL,
                csat REAL,
                llegada REAL,
                FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
            )
            """
        )
        _ensure_survey_metrics_llegada_real(conn)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                prompt_version TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_unified_feedback_date ON unified_feedback(date)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_processed_analysis_status ON processed_analysis(status)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON logs(timestamp)")


def log_event(
    conn: sqlite3.Connection,
    event: Any,
    status: Any,
    latency_ms: Any = 0,
    prompt_version: str = config.PROMPT_VERSION,
) -> None:
    """Inserta evento de log de ejecución."""
    event_value = _to_optional_str(event) or "unknown_event"
    status_value = _to_optional_str(status) or "unknown_status"
    latency_value = _to_optional_int(latency_ms) or 0
    prompt_value = _to_optional_str(prompt_version) or config.PROMPT_VERSION
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with conn:
        conn.execute(
            """
            INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event_value, timestamp, latency_value, status_value, prompt_value),
        )


def compute_record_hash(text: Any, date_str: Any) -> str:
    """Calcula hash md5(text + date) para idempotencia."""
    text_value = _to_optional_str(text) or ""
    date_value = _normalize_date_value(date_str) or ""
    payload = f"{text_value}{date_value}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def insert_unified_feedback(conn: sqlite3.Connection, unified_df: pd.DataFrame) -> dict[str, int]:
    """Inserta feedback unificado en orden de fecha y evita duplicados por hash."""
    result = {"inserted": 0, "skipped": 0}
    if unified_df is None or unified_df.empty:
        return result

    df = unified_df.copy()
    for column in ["text", "rating", "date", "source_name", "source_type", "nps", "csat", "llegada"]:
        if column not in df.columns:
            df[column] = pd.NA

    df["date"] = df["date"].apply(_normalize_date_value)
    df["_sort_date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values(by=["_sort_date", "date"], kind="mergesort").drop(columns=["_sort_date"])

    with conn:
        for record in df.to_dict(orient="records"):
            text_value = _to_optional_str(record.get("text"))
            if text_value is None:
                result["skipped"] += 1
                continue

            date_value = _normalize_date_value(record.get("date"))
            rating_value = _to_optional_float(record.get("rating"))
            source_name_value = _to_optional_str(record.get("source_name"))
            source_type_value = (_to_optional_str(record.get("source_type")) or "WEB").upper()
            record_hash = compute_record_hash(text_value, date_value)

            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO unified_feedback
                (text, rating, date, source_name, source_type, hash)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    text_value,
                    rating_value,
                    date_value,
                    source_name_value,
                    source_type_value,
                    record_hash,
                ),
            )

            unified_id: int | None
            if cursor.rowcount == 1:
                unified_id = int(cursor.lastrowid)
                result["inserted"] += 1
            else:
                result["skipped"] += 1
                existing = conn.execute(
                    "SELECT id FROM unified_feedback WHERE hash = ?",
                    (record_hash,),
                ).fetchone()
                unified_id = int(existing[0]) if existing else None

            if source_type_value != "SURVEY" or unified_id is None:
                continue

            nps_value = _to_optional_float(record.get("nps"))
            csat_value = _to_optional_float(record.get("csat"))
            llegada_value = _to_optional_float(record.get("llegada"))
            if not _has_any_value(nps_value, csat_value, llegada_value):
                continue

            conn.execute(
                """
                INSERT INTO survey_metrics (unified_id, nps, csat, llegada)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(unified_id) DO UPDATE SET
                    nps = excluded.nps,
                    csat = excluded.csat,
                    llegada = excluded.llegada
                """,
                (unified_id, nps_value, csat_value, llegada_value),
            )

    return result


def fetch_pending_feedback(conn: sqlite3.Connection, limit: int | None = None) -> pd.DataFrame:
    """Obtiene feedback sin análisis o marcado como fallido/pendiente."""
    query = """
        SELECT
            u.id AS unified_id,
            u.text,
            u.rating,
            u.date,
            u.source_name,
            u.source_type,
            sm.nps,
            sm.csat,
            sm.llegada,
            pa.status AS analysis_status
        FROM unified_feedback u
        LEFT JOIN processed_analysis pa ON pa.unified_id = u.id
        LEFT JOIN survey_metrics sm ON sm.unified_id = u.id
        WHERE pa.unified_id IS NULL
           OR UPPER(COALESCE(pa.status, '')) IN ('FAILED', 'PENDING')
        ORDER BY u.date ASC, u.id ASC
    """

    params: list[Any] = []
    limit_value = _to_optional_int(limit)
    if limit_value is not None and limit_value > 0:
        query += " LIMIT ?"
        params.append(limit_value)

    return pd.read_sql_query(query, conn, params=params)


def save_batch_results(conn: sqlite3.Connection, results_df: pd.DataFrame) -> None:
    """Persiste resultados de análisis con UPSERT por unified_id."""
    if results_df is None or results_df.empty:
        return

    df = results_df.copy()
    for column in ["unified_id", "sentiment", "topic", "confidence", "inconsistency_flag", "status"]:
        if column not in df.columns:
            df[column] = pd.NA

    rows: list[tuple[int, str | None, str | None, float | None, int | None, str]] = []
    for record in df.to_dict(orient="records"):
        unified_id_value = _to_optional_int(record.get("unified_id"))
        if unified_id_value is None:
            continue

        sentiment_value = _to_optional_str(record.get("sentiment"))
        topic_value = _to_optional_str(record.get("topic"))
        confidence_value = _to_optional_float(record.get("confidence"))
        inconsistency_value = _to_optional_bool_int(record.get("inconsistency_flag"))
        status_value = (_to_optional_str(record.get("status")) or "SUCCESS").upper()

        rows.append(
            (
                unified_id_value,
                sentiment_value,
                topic_value,
                confidence_value,
                inconsistency_value,
                status_value,
            )
        )

    if not rows:
        return

    with conn:
        conn.executemany(
            """
            INSERT INTO processed_analysis
            (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(unified_id) DO UPDATE SET
                sentiment = excluded.sentiment,
                topic = excluded.topic,
                confidence = excluded.confidence,
                inconsistency_flag = excluded.inconsistency_flag,
                status = excluded.status
            """,
            rows,
        )


def mark_batch_failed(conn: sqlite3.Connection, unified_ids: Iterable[Any]) -> None:
    """Marca lote como fallido por cada unified_id recibido."""
    if unified_ids is None:
        return

    candidate_ids: list[int] = []
    for unified_id in unified_ids:
        unified_id_value = _to_optional_int(unified_id)
        if unified_id_value is not None:
            candidate_ids.append(unified_id_value)

    if not candidate_ids:
        return

    placeholders = ",".join("?" for _ in candidate_ids)
    existing_rows = conn.execute(
        f"SELECT id FROM unified_feedback WHERE id IN ({placeholders})",
        tuple(candidate_ids),
    ).fetchall()
    existing_ids = {int(row[0]) for row in existing_rows}
    rows = [(unified_id,) for unified_id in candidate_ids if unified_id in existing_ids]

    if not rows:
        return

    with conn:
        conn.executemany(
            """
            INSERT INTO processed_analysis (unified_id, status)
            VALUES (?, 'FAILED')
            ON CONFLICT(unified_id) DO UPDATE SET
                status = 'FAILED'
            """,
            rows,
        )


def get_joined_feedback_analysis(conn: sqlite3.Connection) -> pd.DataFrame:
    """Retorna vista unificada + métricas de encuesta + análisis procesado."""
    query = """
        SELECT
            u.id AS unified_id,
            u.text,
            u.rating,
            u.date,
            u.source_name,
            u.source_type,
            u.hash,
            sm.nps,
            sm.csat,
            sm.llegada,
            pa.sentiment,
            pa.topic,
            pa.confidence,
            pa.inconsistency_flag,
            pa.status AS analysis_status
        FROM unified_feedback u
        LEFT JOIN survey_metrics sm ON sm.unified_id = u.id
        LEFT JOIN processed_analysis pa ON pa.unified_id = u.id
        ORDER BY u.date ASC, u.id ASC
    """
    return pd.read_sql_query(query, conn)


def get_logs_df(conn: sqlite3.Connection) -> pd.DataFrame:
    """Retorna logs ordenados cronológicamente."""
    query = """
        SELECT id, event, timestamp, latency_ms, status, prompt_version
        FROM logs
        ORDER BY timestamp ASC, id ASC
    """
    return pd.read_sql_query(query, conn)


def hard_reset_database(db_path: str | None = None) -> None:
    """Borra archivo SQLite y recrea el esquema."""
    target = Path(db_path or config.DB_PATH)
    Path(config.DATA_DIR).mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists():
        target.unlink()

    conn = get_connection(str(target))
    try:
        init_db(conn)
    finally:
        conn.close()
