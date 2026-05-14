"""ETL utilities for deterministic hotel reputation analysis."""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

LOG_FILE = Path("app.log")
LOGGER_NAME = "hotel_reputation_app"

REVIEW_REQUIRED_COLUMNS = ["review_text", "rating", "source", "language"]
SURVEY_REQUIRED_COLUMNS = ["nps_score", "csat_score", "ces_score", "arrival_score"]


def setup_logger() -> logging.Logger:
    """Configure app logger and always create app.log."""
    LOG_FILE.touch(exist_ok=True)
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized_df = df.copy()
    normalized_df.columns = [str(col).strip().lower() for col in normalized_df.columns]
    return normalized_df


def _detect_delimiter(raw_text: str, dataset_name: str, logger: logging.Logger) -> str:
    sample = "\n".join(raw_text.splitlines()[:10])
    delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;")
        if dialect.delimiter in {",", ";"}:
            delimiter = dialect.delimiter
    except csv.Error:
        comma_count = sample.count(",")
        semicolon_count = sample.count(";")
        delimiter = ";" if semicolon_count > comma_count else ","
    logger.info("Delimitador detectado en %s: %s", dataset_name, delimiter)
    return delimiter


def _read_csv(file_bytes: bytes, dataset_name: str, logger: logging.Logger) -> pd.DataFrame:
    decoded_text = file_bytes.decode("utf-8-sig", errors="replace")
    delimiter = _detect_delimiter(decoded_text, dataset_name, logger)
    return pd.read_csv(io.BytesIO(file_bytes), sep=delimiter, on_bad_lines="error")


def _read_excel(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")


def _read_by_extension(
    file_bytes: bytes, extension: str, dataset_name: str, logger: logging.Logger
) -> pd.DataFrame:
    ext = extension.lower()
    if ext == ".csv":
        return _read_csv(file_bytes, dataset_name, logger)
    if ext in {".xlsx", ".xls"}:
        return _read_excel(file_bytes)
    raise ValueError(f"Formato no soportado: {extension}")


def load_dataset(
    uploaded_file, sample_path: Path, dataset_name: str, logger: logging.Logger
) -> Tuple[pd.DataFrame, str, Optional[str]]:
    """
    Load dataset from uploaded file or fallback sample.

    Returns:
        (dataframe, source_description, error_message)
    """
    try:
        if uploaded_file is None:
            file_bytes = sample_path.read_bytes()
            df = _read_by_extension(file_bytes, sample_path.suffix, dataset_name, logger)
            return df, f"Datos de ejemplo cargados desde {sample_path.name}", None

        file_bytes = uploaded_file.getvalue()
        extension = Path(uploaded_file.name).suffix
        df = _read_by_extension(file_bytes, extension, dataset_name, logger)
        return df, f"Archivo cargado: {uploaded_file.name}", None
    except Exception as exc:  # pylint: disable=broad-except
        logger.error("Error de parsing en %s: %s", dataset_name, exc)
        return pd.DataFrame(), "Sin datos", f"No se pudo leer {dataset_name}: {exc}"


def validate_columns(
    df: pd.DataFrame, required_columns: list[str], dataset_name: str, logger: logging.Logger
) -> list[str]:
    if df.empty:
        missing = required_columns.copy()
        logger.warning("Columnas faltantes en %s (archivo vacío): %s", dataset_name, missing)
        return missing

    normalized_cols = {str(col).strip().lower() for col in df.columns}
    missing = [col for col in required_columns if col not in normalized_cols]
    if missing:
        logger.warning("Columnas faltantes en %s: %s", dataset_name, missing)
    return missing


def _ensure_columns(
    df: pd.DataFrame, required_columns: list[str], dataset_name: str, logger: logging.Logger
) -> pd.DataFrame:
    normalized = _normalize_columns(df)
    for col in required_columns:
        if col not in normalized.columns:
            logger.warning("Columna %s faltante en %s. Se llena con NULL.", col, dataset_name)
            normalized[col] = pd.NA
    return normalized


def _clean_score_range(
    df: pd.DataFrame,
    column: str,
    min_value: int,
    max_value: int,
    dataset_name: str,
    logger: logging.Logger,
) -> pd.Series:
    numeric = pd.to_numeric(df[column], errors="coerce")
    invalid_mask = numeric.notna() & ~numeric.between(min_value, max_value)
    invalid_count = int(invalid_mask.sum())
    if invalid_count > 0:
        logger.warning(
            "Valores inválidos detectados en %s.%s fuera de rango [%s, %s]: %s",
            dataset_name,
            column,
            min_value,
            max_value,
            invalid_count,
        )
    cleaned = numeric.where(numeric.between(min_value, max_value), pd.NA)
    return cleaned


def etl_reviews(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    cleaned = _ensure_columns(df, REVIEW_REQUIRED_COLUMNS, "reviews", logger)

    cleaned["review_text"] = cleaned["review_text"].astype("string").str.strip()
    cleaned["source"] = cleaned["source"].astype("string").str.strip()
    cleaned["language"] = cleaned["language"].astype("string").str.strip()
    cleaned["rating"] = _clean_score_range(cleaned, "rating", 1, 5, "reviews", logger)

    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    removed = before - len(cleaned)
    if removed > 0:
        logger.info("Duplicados eliminados en reviews: %s", removed)

    return cleaned


def etl_surveys(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    cleaned = _ensure_columns(df, SURVEY_REQUIRED_COLUMNS, "surveys", logger)

    cleaned["nps_score"] = _clean_score_range(cleaned, "nps_score", 0, 10, "surveys", logger)
    cleaned["csat_score"] = _clean_score_range(cleaned, "csat_score", 1, 5, "surveys", logger)
    cleaned["ces_score"] = _clean_score_range(cleaned, "ces_score", 1, 5, "surveys", logger)
    cleaned["arrival_score"] = _clean_score_range(
        cleaned, "arrival_score", 1, 5, "surveys", logger
    )

    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    removed = before - len(cleaned)
    if removed > 0:
        logger.info("Duplicados eliminados en surveys: %s", removed)

    return cleaned
