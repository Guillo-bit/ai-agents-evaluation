"""Módulo de ingesta de reseñas web y encuestas con persistencia idempotente."""

from __future__ import annotations

from hashlib import md5
from pathlib import Path
import sqlite3
from typing import Any, Mapping

import pandas as pd

from .config import DATA_DIR, ensure_data_dir
from .database import create_tables, get_connection, initialize_database

SURVEY_METRICS_STORE_PATH = DATA_DIR / "survey_metrics_store.csv"


def read_table_file(file_path: str | Path, sheet_name: int | str = 0) -> pd.DataFrame:
    """Lee un archivo CSV o Excel y lo retorna como DataFrame."""
    path = Path(file_path)
    if not path.exists():
        msg = f"El archivo no existe: {path}"
        raise FileNotFoundError(msg)

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet_name)

    msg = f"Formato no soportado: {suffix}. Use CSV o Excel."
    raise ValueError(msg)


def normalize_date(value: Any) -> str | None:
    """Normaliza una fecha al formato YYYY-MM-DD; retorna None si es inválida."""
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date().isoformat()


def insert_web_feedback(
    df: pd.DataFrame,
    mapping: Mapping[str, str],
    db_path: str | Path | None = None,
) -> dict[str, int]:
    """Inserta registros WEB en unified_feedback con mapeo manual de columnas."""
    required_keys = ("text", "rating", "date", "source_name")
    _validate_mapping(df=df, mapping=mapping, required_keys=required_keys)
    initialize_database(db_path)

    working_df = _prepare_sorted_df(df=df, date_column=mapping["date"])
    summary = {"insertados": 0, "duplicados": 0, "errores": 0}

    with get_connection(db_path) as connection:
        create_tables(connection)
        for _, row in working_df.iterrows():
            text = _clean_text(row.get(mapping["text"]))
            date_str = row.get("_normalized_date")
            source_name = _clean_text(row.get(mapping["source_name"])) or "WEB"
            rating = _to_float(row.get(mapping["rating"]))

            if not text or not date_str:
                summary["errores"] += 1
                continue

            feedback_hash = _build_hash(text=text, date_str=date_str)
            try:
                connection.execute(
                    """
                    INSERT INTO unified_feedback (text, rating, date, source_name, source_type, hash)
                    VALUES (?, ?, ?, ?, 'WEB', ?)
                    """,
                    (text, rating, date_str, source_name, feedback_hash),
                )
                summary["insertados"] += 1
            except sqlite3.IntegrityError:
                summary["duplicados"] += 1
            except sqlite3.Error:
                summary["errores"] += 1
        connection.commit()

    return summary


def insert_survey_feedback(
    df: pd.DataFrame,
    mapping: Mapping[str, str],
    db_path: str | Path | None = None,
    metrics_store_path: str | Path = SURVEY_METRICS_STORE_PATH,
) -> dict[str, int]:
    """Inserta encuestas en unified_feedback y guarda métricas en CSV idempotente."""
    required_keys = ("text", "date", "source_name")
    _validate_mapping(df=df, mapping=mapping, required_keys=required_keys)
    initialize_database(db_path)

    working_df = _prepare_sorted_df(df=df, date_column=mapping["date"])
    summary = {"insertados": 0, "duplicados": 0, "errores": 0, "metricas_guardadas": 0}
    metrics_rows: list[dict[str, Any]] = []

    with get_connection(db_path) as connection:
        create_tables(connection)
        for _, row in working_df.iterrows():
            text = _clean_text(row.get(mapping["text"]))
            date_str = row.get("_normalized_date")
            source_name = _clean_text(row.get(mapping["source_name"])) or "SURVEY"

            if not text or not date_str:
                summary["errores"] += 1
                continue

            nps = _extract_optional_metric(row=row, mapping=mapping, key="nps")
            csat = _extract_optional_metric(row=row, mapping=mapping, key="csat")
            llegada = _extract_optional_metric(row=row, mapping=mapping, key="llegada")
            rating = _derive_survey_rating(csat=csat, nps=nps)
            feedback_hash = _build_hash(text=text, date_str=date_str)

            try:
                connection.execute(
                    """
                    INSERT INTO unified_feedback (text, rating, date, source_name, source_type, hash)
                    VALUES (?, ?, ?, ?, 'SURVEY', ?)
                    """,
                    (text, rating, date_str, source_name, feedback_hash),
                )
                summary["insertados"] += 1
            except sqlite3.IntegrityError:
                summary["duplicados"] += 1
            except sqlite3.Error:
                summary["errores"] += 1

            metrics_rows.append(
                {
                    "hash": feedback_hash,
                    "date": date_str,
                    "source_name": source_name,
                    "nps": nps,
                    "csat": csat,
                    "llegada": llegada,
                    "rating": rating,
                }
            )
        connection.commit()

    summary["metricas_guardadas"] = append_survey_metrics_store(
        metrics_rows=metrics_rows,
        metrics_store_path=metrics_store_path,
    )
    return summary


def append_survey_metrics_store(
    metrics_rows: list[dict[str, Any]],
    metrics_store_path: str | Path = SURVEY_METRICS_STORE_PATH,
) -> int:
    """Guarda métricas de encuesta en CSV evitando duplicados por hash."""
    if not metrics_rows:
        return 0

    ensure_data_dir()
    store_path = Path(metrics_store_path)
    new_df = pd.DataFrame(metrics_rows).drop_duplicates(subset=["hash"], keep="first")
    new_df["hash"] = new_df["hash"].astype(str)

    if store_path.exists():
        existing_df = pd.read_csv(store_path)
        existing_hashes = set(existing_df["hash"].astype(str)) if "hash" in existing_df else set()
        to_append = new_df[~new_df["hash"].isin(existing_hashes)]
        if to_append.empty:
            return 0
        to_append.to_csv(store_path, mode="a", header=False, index=False, encoding="utf-8")
        return int(len(to_append))

    new_df.to_csv(store_path, index=False, encoding="utf-8")
    return int(len(new_df))


def _prepare_sorted_df(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    """Prepara copia del DataFrame con fecha normalizada y orden ascendente."""
    working_df = df.copy()
    working_df["_normalized_date"] = working_df[date_column].apply(normalize_date)
    return working_df.sort_values("_normalized_date", ascending=True, na_position="last", kind="mergesort")


def _validate_mapping(
    df: pd.DataFrame,
    mapping: Mapping[str, str],
    required_keys: tuple[str, ...],
) -> None:
    """Valida que el mapeo manual incluya claves y columnas requeridas."""
    missing_keys = [key for key in required_keys if key not in mapping]
    if missing_keys:
        msg = f"Faltan claves obligatorias en el mapeo: {', '.join(missing_keys)}"
        raise ValueError(msg)

    missing_columns = [mapping[key] for key in required_keys if mapping[key] not in df.columns]
    if missing_columns:
        msg = f"Columnas no encontradas en DataFrame: {', '.join(missing_columns)}"
        raise ValueError(msg)


def _build_hash(text: str, date_str: str) -> str:
    """Construye hash md5(text+date) para idempotencia de registros."""
    payload = f"{text}{date_str}".encode("utf-8")
    return md5(payload).hexdigest()


def _clean_text(value: Any) -> str:
    """Limpia valores textuales y retorna cadena vacía para nulos."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def _to_float(value: Any) -> float | None:
    """Convierte un valor a float o retorna None si no es válido."""
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_optional_metric(row: pd.Series, mapping: Mapping[str, str], key: str) -> float | None:
    """Extrae una métrica opcional del mapeo, retornando None si no existe."""
    column_name = mapping.get(key)
    if not column_name or column_name not in row.index:
        return None
    return _to_float(row.get(column_name))


def _derive_survey_rating(csat: float | None, nps: float | None) -> float | None:
    """Deriva el rating de encuesta usando CSAT o NPS reescalado a 1-5."""
    if csat is not None:
        return max(1.0, min(5.0, csat))
    if nps is not None:
        rescaled = 1.0 + (max(0.0, min(10.0, nps)) / 10.0) * 4.0
        return round(rescaled, 2)
    return None


__all__ = [
    "SURVEY_METRICS_STORE_PATH",
    "append_survey_metrics_store",
    "insert_survey_feedback",
    "insert_web_feedback",
    "normalize_date",
    "read_table_file",
]
