from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Any

import pandas as pd

REVIEW_REQUIRED_COLUMNS = ["review_text", "rating", "source", "language"]
SURVEY_REQUIRED_COLUMNS = ["nps_score", "csat_score", "ces_score", "arrival_score"]


def setup_logging(log_path: str | Path = "app.log") -> logging.Logger:
    """Configura logging de archivo y garantiza la creación de app.log."""
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.touch(exist_ok=True)

    logger = logging.getLogger("hotel_reputation_app")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    resolved = str(log_file.resolve())
    has_target_handler = any(
        isinstance(handler, logging.FileHandler) and handler.baseFilename == resolved
        for handler in logger.handlers
    )

    if not has_target_handler:
        file_handler = logging.FileHandler(resolved, encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        )
        logger.addHandler(file_handler)

    return logger


LOGGER = setup_logging()


def detect_delimiter(text_sample: str) -> str:
    try:
        detected = csv.Sniffer().sniff(text_sample, delimiters=",;")
        delimiter = detected.delimiter
    except Exception:
        non_empty_lines = [line for line in text_sample.splitlines() if line.strip()]
        header_line = non_empty_lines[0] if non_empty_lines else text_sample
        comma_count = header_line.count(",")
        semicolon_count = header_line.count(";")
        delimiter = ";" if semicolon_count > comma_count else ","
    LOGGER.info("Delimitador detectado: %s", delimiter)
    return delimiter


def _decode_bytes(file_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="replace")


def _read_csv_bytes(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    text = _decode_bytes(file_bytes)
    delimiter = detect_delimiter(text[:5000])
    try:
        return pd.read_csv(io.StringIO(text), sep=delimiter, engine="python")
    except Exception as exc:  # pragma: no cover - depende de input externo
        LOGGER.error("Error de parsing CSV en '%s': %s", file_name, exc)
        raise ValueError(
            f"No se pudo leer el archivo CSV '{file_name}'. Verifica formato y delimitador."
        ) from exc


def _read_excel_bytes(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    try:
        return pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")
    except Exception as exc:  # pragma: no cover - depende de input externo
        LOGGER.error("Error de parsing Excel en '%s': %s", file_name, exc)
        raise ValueError(
            f"No se pudo leer el archivo Excel '{file_name}'. Verifica estructura y hoja."
        ) from exc


def read_uploaded_tabular(uploaded_file: Any, dataset_name: str) -> pd.DataFrame:
    file_name = str(uploaded_file.name)
    file_name_lower = file_name.lower()
    file_bytes = uploaded_file.getvalue()

    if file_name_lower.endswith(".csv"):
        return _read_csv_bytes(file_bytes, file_name)
    if file_name_lower.endswith(".xlsx") or file_name_lower.endswith(".xls"):
        return _read_excel_bytes(file_bytes, file_name)

    LOGGER.error(
        "Formato no soportado para '%s' (%s). Dataset: %s",
        file_name,
        Path(file_name).suffix,
        dataset_name,
    )
    raise ValueError(
        f"Formato no soportado en '{file_name}'. Usa CSV o Excel (.xlsx/.xls)."
    )


def read_local_tabular(path: Path, dataset_name: str) -> pd.DataFrame:
    try:
        if path.suffix.lower() == ".csv":
            return _read_csv_bytes(path.read_bytes(), path.name)
        if path.suffix.lower() in {".xlsx", ".xls"}:
            return _read_excel_bytes(path.read_bytes(), path.name)
        raise ValueError(
            f"Formato local no soportado para {dataset_name}: {path.suffix.lower()}"
        )
    except Exception as exc:
        LOGGER.error("Error al leer archivo local '%s': %s", path.as_posix(), exc)
        raise


def load_data_with_fallback(
    reviews_file: Any | None,
    surveys_file: Any | None,
    data_dir: str | Path = "data",
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, str]]:
    data_path = Path(data_dir)
    reviews_sample_path = data_path / "reviews_sample.csv"
    surveys_sample_path = data_path / "surveys_sample.csv"

    messages: list[str] = []
    source_info: dict[str, str] = {}

    if reviews_file is None:
        reviews_df = read_local_tabular(reviews_sample_path, "reviews")
        source_info["reviews"] = "sample"
        messages.append(
            "No se cargó archivo de reseñas. Se usarán datos de ejemplo (reviews_sample.csv)."
        )
    else:
        try:
            reviews_df = read_uploaded_tabular(reviews_file, "reviews")
            source_info["reviews"] = "uploaded"
        except Exception as exc:
            LOGGER.error("Error de parsing en archivo de reseñas: %s", exc)
            messages.append(
                f"{exc} Se cargará automáticamente reviews_sample.csv como respaldo."
            )
            reviews_df = read_local_tabular(reviews_sample_path, "reviews")
            source_info["reviews"] = "sample_fallback"

    if surveys_file is None:
        surveys_df = read_local_tabular(surveys_sample_path, "surveys")
        source_info["surveys"] = "sample"
        messages.append(
            "No se cargó archivo de encuestas. Se usarán datos de ejemplo (surveys_sample.csv)."
        )
    else:
        try:
            surveys_df = read_uploaded_tabular(surveys_file, "surveys")
            source_info["surveys"] = "uploaded"
        except Exception as exc:
            LOGGER.error("Error de parsing en archivo de encuestas: %s", exc)
            messages.append(
                f"{exc} Se cargará automáticamente surveys_sample.csv como respaldo."
            )
            surveys_df = read_local_tabular(surveys_sample_path, "surveys")
            source_info["surveys"] = "sample_fallback"

    return reviews_df, surveys_df, messages, source_info


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output.columns = [str(column).strip().lower() for column in output.columns]
    return output


def validate_input_columns(
    reviews_df: pd.DataFrame, surveys_df: pd.DataFrame
) -> dict[str, list[str]]:
    reviews_columns = [str(column).strip().lower() for column in reviews_df.columns]
    surveys_columns = [str(column).strip().lower() for column in surveys_df.columns]

    missing_reviews = [
        column for column in REVIEW_REQUIRED_COLUMNS if column not in reviews_columns
    ]
    missing_surveys = [
        column for column in SURVEY_REQUIRED_COLUMNS if column not in surveys_columns
    ]

    if missing_reviews:
        LOGGER.warning("Columnas faltantes en reviews: %s", missing_reviews)
    if missing_surveys:
        LOGGER.warning("Columnas faltantes en surveys: %s", missing_surveys)

    return {"reviews_missing": missing_reviews, "surveys_missing": missing_surveys}


def _ensure_columns(df: pd.DataFrame, required_columns: list[str]) -> pd.DataFrame:
    output = df.copy()
    for column in required_columns:
        if column not in output.columns:
            output[column] = pd.NA
    return output


def _nullify_out_of_range(
    df: pd.DataFrame,
    column: str,
    min_value: float,
    max_value: float,
    dataset_name: str,
) -> pd.DataFrame:
    output = df.copy()
    invalid_mask = output[column].notna() & ~output[column].between(min_value, max_value)
    invalid_count = int(invalid_mask.sum())
    if invalid_count > 0:
        LOGGER.warning(
            "Valores inválidos detectados en %s.%s (fuera de rango %s-%s): %s",
            dataset_name,
            column,
            min_value,
            max_value,
            invalid_count,
        )
        output.loc[invalid_mask, column] = pd.NA
    return output


def run_etl(
    reviews_df: pd.DataFrame, surveys_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    reviews = normalize_columns(reviews_df)
    surveys = normalize_columns(surveys_df)

    reviews = _ensure_columns(reviews, REVIEW_REQUIRED_COLUMNS)
    surveys = _ensure_columns(surveys, SURVEY_REQUIRED_COLUMNS)

    reviews = reviews[REVIEW_REQUIRED_COLUMNS].copy()
    surveys = surveys[SURVEY_REQUIRED_COLUMNS].copy()

    reviews["review_text"] = (
        reviews["review_text"].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    )
    reviews["source"] = reviews["source"].astype("string").str.strip()
    reviews["language"] = reviews["language"].astype("string").str.strip()
    reviews["rating"] = pd.to_numeric(reviews["rating"], errors="coerce")

    surveys["nps_score"] = pd.to_numeric(surveys["nps_score"], errors="coerce")
    surveys["csat_score"] = pd.to_numeric(surveys["csat_score"], errors="coerce")
    surveys["ces_score"] = pd.to_numeric(surveys["ces_score"], errors="coerce")
    surveys["arrival_score"] = pd.to_numeric(surveys["arrival_score"], errors="coerce")

    reviews_before = len(reviews)
    surveys_before = len(surveys)
    reviews = reviews.drop_duplicates(keep="first")
    surveys = surveys.drop_duplicates(keep="first")
    removed_reviews = reviews_before - len(reviews)
    removed_surveys = surveys_before - len(surveys)
    if removed_reviews > 0:
        LOGGER.info("Duplicados eliminados en reviews: %s", removed_reviews)
    if removed_surveys > 0:
        LOGGER.info("Duplicados eliminados en surveys: %s", removed_surveys)

    reviews = _nullify_out_of_range(reviews, "rating", 1, 5, "reviews")
    surveys = _nullify_out_of_range(surveys, "nps_score", 0, 10, "surveys")
    surveys = _nullify_out_of_range(surveys, "csat_score", 1, 5, "surveys")
    surveys = _nullify_out_of_range(surveys, "ces_score", 1, 5, "surveys")
    surveys = _nullify_out_of_range(surveys, "arrival_score", 1, 5, "surveys")

    return reviews, surveys
