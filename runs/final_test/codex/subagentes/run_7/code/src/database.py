"""Capa de persistencia SQLite para feedback hotelero."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Any

import pandas as pd

from src.config import PROMPT_VERSION, RUTA_SQLITE


def obtener_conexion() -> sqlite3.Connection:
    """Crea una conexion SQLite con claves foraneas habilitadas."""
    RUTA_SQLITE.parent.mkdir(parents=True, exist_ok=True)
    conexion = sqlite3.connect(RUTA_SQLITE)
    conexion.row_factory = sqlite3.Row
    conexion.execute("PRAGMA foreign_keys = ON;")
    return conexion


def inicializar_db() -> None:
    """Crea las tablas base si no existen."""
    ddl_unified_feedback = """
    CREATE TABLE IF NOT EXISTS unified_feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        text TEXT NOT NULL,
        rating REAL,
        date TEXT NOT NULL,
        source_name TEXT NOT NULL,
        source_type TEXT NOT NULL CHECK(source_type IN ('WEB','SURVEY')),
        hash TEXT NOT NULL UNIQUE
    );
    """
    ddl_processed_analysis = """
    CREATE TABLE IF NOT EXISTS processed_analysis (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        unified_id INTEGER NOT NULL UNIQUE,
        sentiment TEXT,
        topic TEXT,
        confidence REAL,
        inconsistency_flag INTEGER DEFAULT 0,
        status TEXT NOT NULL CHECK(status IN ('SUCCESS','FAILED')),
        FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
    );
    """
    ddl_logs = """
    CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        event TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        latency_ms INTEGER,
        status TEXT NOT NULL,
        prompt_version TEXT NOT NULL
    );
    """
    ddl_survey_metrics = """
    CREATE TABLE IF NOT EXISTS survey_metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        unified_id INTEGER NOT NULL UNIQUE,
        survey_id TEXT,
        nps REAL,
        csat REAL,
        llegada REAL,
        ces REAL,
        FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
    );
    """
    try:
        with obtener_conexion() as conexion:
            cursor = conexion.cursor()
            cursor.execute(ddl_unified_feedback)
            cursor.execute(ddl_processed_analysis)
            cursor.execute(ddl_survey_metrics)
            cursor.execute(ddl_logs)
            conexion.commit()
    except sqlite3.Error as error:
        print(f"[DB][ERROR] No se pudo inicializar la base: {error}")


def registrar_log(
    event: str,
    status: str,
    latency_ms: int | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> None:
    """Registra un evento en consola y en la tabla logs."""
    timestamp = datetime.utcnow().isoformat(timespec="seconds")
    print(
        f"[LOG] timestamp={timestamp} event={event} status={status} "
        f"latency_ms={latency_ms} prompt_version={prompt_version}"
    )
    try:
        with obtener_conexion() as conexion:
            conexion.execute(
                """
                INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
                VALUES (?, ?, ?, ?, ?);
                """,
                (event, timestamp, latency_ms, status, prompt_version),
            )
            conexion.commit()
    except sqlite3.Error as error:
        print(f"[DB][ERROR] No se pudo registrar log: {error}")


def insertar_unified_feedback(registros: list[dict[str, Any]]) -> tuple[int, int]:
    """Inserta feedback unificado de forma idempotente usando hash."""
    if not registros:
        return 0, 0

    insertados = 0
    ignorados = 0
    sql = """
    INSERT OR IGNORE INTO unified_feedback
    (text, rating, date, source_name, source_type, hash)
    VALUES (?, ?, ?, ?, ?, ?);
    """

    try:
        with obtener_conexion() as conexion:
            cursor = conexion.cursor()
            for registro in registros:
                cursor.execute(
                    sql,
                    (
                        registro.get("text", ""),
                        registro.get("rating"),
                        registro.get("date", ""),
                        registro.get("source_name", ""),
                        registro.get("source_type", ""),
                        registro.get("hash", ""),
                    ),
                )
                if cursor.rowcount == 1:
                    insertados += 1
                else:
                    ignorados += 1
            conexion.commit()
    except sqlite3.Error as error:
        print(f"[DB][ERROR] Fallo al insertar feedback: {error}")

    return insertados, ignorados


def obtener_ids_unified_por_hashes(hashes: list[str]) -> dict[str, int]:
    """Retorna un mapeo hash -> unified_id para los hashes solicitados."""
    if not hashes:
        return {}

    hashes_unicos = sorted(set(hashes))
    placeholders = ",".join(["?"] * len(hashes_unicos))
    query = f"""
    SELECT id, hash
    FROM unified_feedback
    WHERE hash IN ({placeholders});
    """

    try:
        with obtener_conexion() as conexion:
            filas = conexion.execute(query, hashes_unicos).fetchall()
            return {str(fila["hash"]): int(fila["id"]) for fila in filas}
    except sqlite3.Error as error:
        print(f"[DB][ERROR] Fallo al obtener IDs por hash: {error}")
        return {}


def obtener_pendientes(limit: int | None = None) -> list[dict[str, Any]]:
    """Obtiene feedback pendiente de analisis ordenado por fecha ascendente."""
    query = """
    SELECT u.*
    FROM unified_feedback u
    LEFT JOIN processed_analysis p ON p.unified_id = u.id
    WHERE p.unified_id IS NULL
    ORDER BY u.date ASC
    """
    parametros: tuple[Any, ...] = ()
    if limit is not None:
        query += " LIMIT ?"
        parametros = (limit,)

    try:
        with obtener_conexion() as conexion:
            filas = conexion.execute(query, parametros).fetchall()
            return [dict(fila) for fila in filas]
    except sqlite3.Error as error:
        print(f"[DB][ERROR] Fallo al obtener pendientes: {error}")
        return []


def guardar_resultados_analisis(resultados: list[dict[str, Any]]) -> None:
    """Guarda resultados de NLP por lote sobre processed_analysis."""
    if not resultados:
        return

    sql = """
    INSERT INTO processed_analysis
    (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
    VALUES (?, ?, ?, ?, ?, ?)
    ON CONFLICT(unified_id) DO UPDATE SET
        sentiment = excluded.sentiment,
        topic = excluded.topic,
        confidence = excluded.confidence,
        inconsistency_flag = excluded.inconsistency_flag,
        status = excluded.status;
    """
    try:
        with obtener_conexion() as conexion:
            parametros = [
                (
                    resultado.get("unified_id"),
                    resultado.get("sentiment"),
                    resultado.get("topic"),
                    resultado.get("confidence"),
                    resultado.get("inconsistency_flag", 0),
                    resultado.get("status", "FAILED"),
                )
                for resultado in resultados
            ]
            conexion.executemany(sql, parametros)
            conexion.commit()
    except sqlite3.Error as error:
        print(f"[DB][ERROR] Fallo al guardar analisis: {error}")


def guardar_metricas_encuesta(metricas: list[dict[str, Any]]) -> int:
    """Guarda metricas de encuestas con upsert por unified_id."""
    if not metricas:
        return 0

    sql = """
    INSERT INTO survey_metrics (unified_id, survey_id, nps, csat, llegada, ces)
    VALUES (?, ?, ?, ?, ?, ?)
    ON CONFLICT(unified_id) DO UPDATE SET
        survey_id = excluded.survey_id,
        nps = excluded.nps,
        csat = excluded.csat,
        llegada = excluded.llegada,
        ces = excluded.ces;
    """
    try:
        with obtener_conexion() as conexion:
            parametros = [
                (
                    metrica.get("unified_id"),
                    metrica.get("survey_id"),
                    metrica.get("nps"),
                    metrica.get("csat"),
                    metrica.get("llegada"),
                    metrica.get("ces"),
                )
                for metrica in metricas
            ]
            conexion.executemany(sql, parametros)
            conexion.commit()
            return len(parametros)
    except sqlite3.Error as error:
        print(f"[DB][ERROR] Fallo al guardar metricas de encuesta: {error}")
        return 0


def hard_reset_db(confirmado: bool) -> bool:
    """Elimina tablas y recrea el esquema solo con confirmacion explicita."""
    if not confirmado:
        return False

    try:
        with obtener_conexion() as conexion:
            cursor = conexion.cursor()
            cursor.execute("DROP TABLE IF EXISTS processed_analysis;")
            cursor.execute("DROP TABLE IF EXISTS survey_metrics;")
            cursor.execute("DROP TABLE IF EXISTS unified_feedback;")
            cursor.execute("DROP TABLE IF EXISTS logs;")
            conexion.commit()
        inicializar_db()
        return True
    except sqlite3.Error as error:
        print(f"[DB][ERROR] Fallo en hard reset: {error}")
        return False


def cargar_feedback_procesado() -> pd.DataFrame:
    """Carga feedback con analisis para dashboard y calculo de KPIs."""
    query = """
    SELECT
        u.id AS unified_id,
        u.text,
        u.rating,
        u.date,
        u.source_name,
        u.source_type,
        u.hash,
        p.id AS analysis_id,
        p.sentiment,
        p.topic,
        p.confidence,
        p.inconsistency_flag,
        p.status,
        m.nps,
        m.csat,
        m.llegada,
        m.ces
    FROM unified_feedback u
    INNER JOIN processed_analysis p ON p.unified_id = u.id
    LEFT JOIN survey_metrics m ON m.unified_id = u.id
    ORDER BY u.date ASC;
    """
    try:
        with obtener_conexion() as conexion:
            return pd.read_sql_query(query, conexion)
    except sqlite3.Error as error:
        print(f"[DB][ERROR] Fallo al cargar feedback procesado: {error}")
        return pd.DataFrame(
            columns=[
                "unified_id",
                "text",
                "rating",
                "date",
                "source_name",
                "source_type",
                "hash",
                "analysis_id",
                "sentiment",
                "topic",
                "confidence",
                "inconsistency_flag",
                "status",
                "nps",
                "csat",
                "llegada",
                "ces",
            ]
        )
