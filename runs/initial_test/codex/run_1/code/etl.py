"""ETL utilities for deterministic hotel reputation analysis."""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER_NAME = "hotel_reputation_app"

REVIEW_REQUIRED_COLUMNS = ["review_text", "rating", "source", "language"]
SURVEY_REQUIRED_COLUMNS = ["nps_score", "csat_score", "ces_score", "arrival_score"]


def setup_logger(log_path: str = "app.log") -> logging.Logger:
    """Create a file logger and ensure app.log always exists."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.info("Logger initialized.")
    return logger


def _detect_csv_delimiter(content: bytes, logger: logging.Logger, dataset_name: str) -> str:
    sample = content[:4096].decode("utf-8", errors="ignore")
    first_line = sample.splitlines()[0] if sample.splitlines() else ""

    try:
        sniffed = csv.Sniffer().sniff(sample, delimiters=",;")
        delimiter = sniffed.delimiter
    except Exception:
        delimiter = ";" if first_line.count(";") > first_line.count(",") else ","

    logger.info("Detected delimiter for %s: '%s'", dataset_name, delimiter)
    return delimiter


def _read_file_bytes(file_or_path: Any) -> tuple[bytes, str]:
    if isinstance(file_or_path, (str, Path)):
        path = Path(file_or_path)
        return path.read_bytes(), path.name

    file_or_path.seek(0)
    payload = file_or_path.read()
    name = getattr(file_or_path, "name", "uploaded_file")
    return payload, name


def read_tabular_data(file_or_path: Any, dataset_name: str, logger: logging.Logger) -> pd.DataFrame:
    payload, filename = _read_file_bytes(file_or_path)
    suffix = Path(filename).suffix.lower()

    try:
        if suffix in [".csv", ".txt"]:
            delimiter = _detect_csv_delimiter(payload, logger, dataset_name)
            return pd.read_csv(io.BytesIO(payload), sep=delimiter, engine="python")

        if suffix in [".xlsx", ".xlsm", ".xltx", ".xltm"]:
            return pd.read_excel(io.BytesIO(payload), engine="openpyxl")

        raise ValueError(
            f"Formato no soportado para {dataset_name}: {suffix or 'sin extensión'}."
        )
    except Exception as exc:
        logger.exception("Parsing error for %s (%s): %s", dataset_name, filename, exc)
        raise


def load_with_fallback(
    uploaded_file: Any,
    sample_path: str | Path,
    dataset_name: str,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, str, bool]:
    """Load user file; fallback to sample on failure or missing file."""
    sample_path = Path(sample_path)

    if uploaded_file is None:
        df = read_tabular_data(sample_path, dataset_name, logger)
        msg = f"No se cargó archivo de {dataset_name}. Se usaron datos de ejemplo."
        logger.info(msg)
        return df, msg, True

    try:
        df = read_tabular_data(uploaded_file, dataset_name, logger)
        msg = f"Archivo de {dataset_name} cargado correctamente."
        logger.info(msg)
        return df, msg, False
    except Exception:
        logger.error(
            "Falling back to sample for %s after upload parsing failure.", dataset_name
        )
        df = read_tabular_data(sample_path, dataset_name, logger)
        msg = (
            f"No se pudo leer el archivo de {dataset_name} cargado. "
            "Se usaron datos de ejemplo."
        )
        return df, msg, True


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {col: str(col).strip().lower() for col in df.columns}
    return df.rename(columns=renamed)


def _ensure_required_columns(
    df: pd.DataFrame, required_columns: list[str], dataset_name: str, logger: logging.Logger
) -> pd.DataFrame:
    for col in required_columns:
        if col not in df.columns:
            df[col] = pd.NA
            logger.warning("Missing column in %s: %s", dataset_name, col)
    return df


def _drop_exact_duplicates(df: pd.DataFrame, dataset_name: str, logger: logging.Logger) -> pd.DataFrame:
    duplicates = int(df.duplicated().sum())
    if duplicates > 0:
        logger.info("Exact duplicates removed in %s: %s", dataset_name, duplicates)
        df = df.drop_duplicates()
    return df


def _coerce_numeric_with_range(
    series: pd.Series,
    min_value: float,
    max_value: float,
    column_name: str,
    dataset_name: str,
    logger: logging.Logger,
) -> pd.Series:
    original_non_null = int(series.notna().sum())
    numeric = pd.to_numeric(series, errors="coerce")
    out_of_range = numeric.notna() & ~numeric.between(min_value, max_value)
    non_numeric = original_non_null - int(numeric.notna().sum())
    invalid_total = int(out_of_range.sum()) + max(non_numeric, 0)

    if invalid_total > 0:
        logger.warning(
            "Invalid values detected in %s.%s: %s",
            dataset_name,
            column_name,
            invalid_total,
        )

    cleaned = numeric.where(numeric.between(min_value, max_value), pd.NA)
    return cleaned


def etl_reviews(raw_reviews: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    df = normalize_columns(raw_reviews.copy())
    df = _ensure_required_columns(df, REVIEW_REQUIRED_COLUMNS, "reviews", logger)
    df = _drop_exact_duplicates(df, "reviews", logger)

    df["review_text"] = df["review_text"].astype("string").str.strip()
    df["source"] = df["source"].astype("string").str.strip()
    df["language"] = df["language"].astype("string").str.strip()
    df["rating"] = _coerce_numeric_with_range(
        df["rating"], 1, 5, "rating", "reviews", logger
    ).astype("Float64")

    return df


def etl_surveys(raw_surveys: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    df = normalize_columns(raw_surveys.copy())
    df = _ensure_required_columns(df, SURVEY_REQUIRED_COLUMNS, "surveys", logger)
    df = _drop_exact_duplicates(df, "surveys", logger)

    ranges = {
        "nps_score": (0, 10),
        "csat_score": (1, 5),
        "ces_score": (1, 5),
        "arrival_score": (1, 5),
    }

    for col, (min_v, max_v) in ranges.items():
        df[col] = _coerce_numeric_with_range(
            df[col], min_v, max_v, col, "surveys", logger
        ).astype("Float64")

    return df
