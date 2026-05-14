"""
Modulo de base de datos SQLite para la aplicacion de analisis de feedback hotelero.
Gestiona las tablas de feedback unificado, analisis procesado y logs.
"""

import hashlib
import sqlite3
from datetime import datetime

import pandas as pd

DB_NAME = "hotel_feedback.db"


def get_connection(db_path: str = DB_NAME) -> sqlite3.Connection:
    """Retorna una conexion a la base de datos SQLite."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str = DB_NAME) -> sqlite3.Connection:
    """Crea las tablas si no existen y retorna la conexion."""
    conn = get_connection(db_path)
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT,
            source_name TEXT,
            source_type TEXT CHECK(source_type IN ('WEB','SURVEY')),
            hash TEXT UNIQUE
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER,
            sentiment TEXT CHECK(sentiment IN ('Positivo','Neutral','Negativo')),
            topic TEXT CHECK(topic IN ('Staff','Limpieza','Comida','Precio','Instalaciones','Check-in/out')),
            confidence REAL,
            inconsistency_flag INTEGER DEFAULT 0,
            status TEXT CHECK(status IN ('SUCCESS','FAILED')),
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id)
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event TEXT,
            timestamp TEXT,
            latency_ms REAL,
            status TEXT,
            prompt_version TEXT
        )
        """
    )

    conn.commit()
    return conn


def _compute_hash(text: str, date: str) -> str:
    """Calcula el hash MD5 a partir del texto y la fecha."""
    raw = f"{text}{date}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def insert_unified_feedback(conn: sqlite3.Connection, records: list[dict]) -> int:
    """
    Inserta registros en unified_feedback usando INSERT OR IGNORE para idempotencia.
    Retorna la cantidad de registros efectivamente insertados.
    """
    inserted = 0
    cursor = conn.cursor()

    for record in records:
        record_hash = _compute_hash(
            str(record.get("text", "")),
            str(record.get("date", "")),
        )
        cursor.execute(
            """
            INSERT OR IGNORE INTO unified_feedback
                (text, rating, date, source_name, source_type, hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                record.get("text"),
                record.get("rating"),
                record.get("date"),
                record.get("source_name"),
                record.get("source_type"),
                record_hash,
            ),
        )
        inserted += cursor.rowcount

    conn.commit()
    return inserted


def get_pending_records(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Retorna un DataFrame con los registros de unified_feedback
    que aun no tienen entrada en processed_analysis.
    """
    query = """
        SELECT uf.*
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
        WHERE pa.id IS NULL
    """
    return pd.read_sql_query(query, conn)


def insert_analysis_results(conn: sqlite3.Connection, results: list[dict]) -> None:
    """Inserta resultados de analisis en la tabla processed_analysis."""
    cursor = conn.cursor()

    for result in results:
        cursor.execute(
            """
            INSERT INTO processed_analysis
                (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                result.get("unified_id"),
                result.get("sentiment"),
                result.get("topic"),
                result.get("confidence"),
                result.get("inconsistency_flag", 0),
                result.get("status"),
            ),
        )

    conn.commit()


def insert_log(
    conn: sqlite3.Connection,
    event: str,
    latency_ms: float,
    status: str,
    prompt_version: str = "v1.0",
) -> None:
    """Inserta una entrada en la tabla de logs con la marca de tiempo actual."""
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            event,
            datetime.now().isoformat(),
            latency_ms,
            status,
            prompt_version,
        ),
    )
    conn.commit()


def get_all_feedback_with_analysis(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Retorna un DataFrame con el JOIN entre unified_feedback y processed_analysis.
    """
    query = """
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
            pa.status
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
    """
    return pd.read_sql_query(query, conn)


def get_all_logs(conn: sqlite3.Connection) -> pd.DataFrame:
    """Retorna un DataFrame con todos los registros de la tabla logs."""
    return pd.read_sql_query("SELECT * FROM logs", conn)


def hard_reset(db_path: str = DB_NAME) -> None:
    """Elimina todas las tablas y las vuelve a crear desde cero."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS processed_analysis")
    cursor.execute("DROP TABLE IF EXISTS unified_feedback")
    cursor.execute("DROP TABLE IF EXISTS logs")
    conn.commit()
    conn.close()
    init_db(db_path)
