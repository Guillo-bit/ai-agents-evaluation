"""Utilidades para carga de archivos tabulares y mapeo al modelo unificado."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from .config import MAX_TEXT_CHARS

WEB_MAPPING_KEYS = ("fuente", "autor", "fecha", "calificacion", "comentario")
SURVEY_MAPPING_KEYS = ("id", "fecha", "nps", "csat", "llegada", "comentario")
_NUMERIC_CLEAN_RE = re.compile(r"[^0-9,.\-+]")


def read_table_file(uploaded_file: Any) -> pd.DataFrame:
    """Lee un archivo CSV o Excel y devuelve un DataFrame."""
    if uploaded_file is None:
        raise ValueError("No se recibio ningun archivo para cargar.")

    file_name = _resolve_file_name(uploaded_file)
    extension = Path(file_name).suffix.lower()
    _rewind_if_possible(uploaded_file)

    try:
        if extension == ".csv":
            return pd.read_csv(uploaded_file)
        if extension in {".xlsx", ".xls"}:
            return pd.read_excel(uploaded_file)
    except Exception as exc:  # pragma: no cover - depende del contenido del archivo
        raise ValueError(
            f"No se pudo leer el archivo '{file_name}'. Verifique el formato y contenido."
        ) from exc

    raise ValueError("Formato no soportado. Use un archivo CSV, XLSX o XLS.")


def build_web_records(
    df: pd.DataFrame,
    mapping: Mapping[str, str],
    source_name_default: str = "Reseñas Web",
) -> list[dict[str, Any]]:
    """Mapea reseñas web al esquema unificado para insercion en base de datos."""
    _validate_mapping(mapping, WEB_MAPPING_KEYS)

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        text_value = _truncate_text(_as_text(_mapped_value(row, mapping, "comentario")))
        if not text_value:
            continue

        raw_date = _mapped_value(row, mapping, "fecha")
        date_value = _parse_date_iso(raw_date) or _as_text(raw_date)
        if not date_value:
            continue

        source_name = (
            _as_text(_mapped_value(row, mapping, "fuente"))
            or _as_text(_mapped_value(row, mapping, "autor"))
            or source_name_default
        )

        records.append(
            {
                "text": text_value,
                "rating": _parse_numeric(_mapped_value(row, mapping, "calificacion")),
                "date": date_value,
                "source_name": source_name,
                "source_type": "WEB",
                "nps": None,
                "csat": None,
                "llegada": None,
            }
        )

    return records


def build_survey_records(
    df: pd.DataFrame,
    mapping: Mapping[str, str],
    source_name_default: str = "Encuesta Interna",
) -> list[dict[str, Any]]:
    """Mapea encuestas internas al esquema unificado para insercion en base de datos."""
    _validate_mapping(mapping, SURVEY_MAPPING_KEYS)

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        text_value = _truncate_text(_as_text(_mapped_value(row, mapping, "comentario")))
        if not text_value:
            continue

        raw_date = _mapped_value(row, mapping, "fecha")
        date_value = _parse_date_iso(raw_date) or _as_text(raw_date)
        if not date_value:
            continue

        nps_value = _parse_numeric(_mapped_value(row, mapping, "nps"))
        csat_value = _parse_numeric(_mapped_value(row, mapping, "csat"))
        rating_value = csat_value if csat_value is not None else nps_value

        records.append(
            {
                "text": text_value,
                "rating": rating_value,
                "date": date_value,
                "source_name": _as_text(_mapped_value(row, mapping, "id"))
                or source_name_default,
                "source_type": "SURVEY",
                "nps": nps_value,
                "csat": csat_value,
                "llegada": _parse_llegada(_mapped_value(row, mapping, "llegada")),
            }
        )

    return records


def load_sample_dataframes(data_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carga los CSV de muestra de reseñas web y encuestas internas."""
    base_dir = Path(data_dir)
    reviews_path = base_dir / "web_reviews_sample.csv"
    surveys_path = base_dir / "internal_surveys_sample.csv"

    try:
        reviews_df = pd.read_csv(reviews_path)
        surveys_df = pd.read_csv(surveys_path)
    except FileNotFoundError as exc:
        missing_path = exc.filename or "ruta desconocida"
        raise ValueError(f"No se encontro el archivo de muestra: {missing_path}") from exc
    except Exception as exc:  # pragma: no cover - depende del sistema de archivos
        raise ValueError("No se pudieron cargar los archivos de muestra.") from exc

    return reviews_df, surveys_df


def _validate_mapping(mapping: Mapping[str, str], required_keys: tuple[str, ...]) -> None:
    missing_keys = [key for key in required_keys if key not in mapping]
    if missing_keys:
        missing_text = ", ".join(missing_keys)
        raise ValueError(f"El mapeo no incluye las llaves requeridas: {missing_text}.")


def _mapped_value(row: pd.Series, mapping: Mapping[str, str], key: str) -> Any:
    column_name = mapping.get(key)
    if not column_name:
        return None
    return row.get(column_name)


def _resolve_file_name(uploaded_file: Any) -> str:
    file_name = getattr(uploaded_file, "name", None)
    if file_name:
        return str(file_name)
    if isinstance(uploaded_file, (str, Path)):
        return str(uploaded_file)
    raise ValueError("No se pudo identificar el nombre del archivo cargado.")


def _rewind_if_possible(file_obj: Any) -> None:
    seek_fn = getattr(file_obj, "seek", None)
    if callable(seek_fn):
        try:
            seek_fn(0)
        except Exception:
            return


def _as_text(value: Any) -> str | None:
    if _is_missing(value):
        return None
    normalized = str(value).strip()
    return normalized or None


def _truncate_text(value: str | None) -> str | None:
    if value is None:
        return None
    return value[:MAX_TEXT_CHARS]


def _parse_numeric(value: Any) -> float | None:
    """Convierte valores heterogeneos a float de forma tolerante."""
    if _is_missing(value) or isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        numeric_value = float(value)
        if math.isnan(numeric_value) or math.isinf(numeric_value):
            return None
        return numeric_value

    text = str(value).strip().replace("\u00a0", "").replace(" ", "")
    text = _NUMERIC_CLEAN_RE.sub("", text)
    if not text or text in {"-", "+", ".", ",", "-.", "+.", "-,", "+,"}:
        return None

    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")

    try:
        numeric_value = float(text)
    except ValueError:
        return None

    if math.isnan(numeric_value) or math.isinf(numeric_value):
        return None
    return numeric_value


def _parse_llegada(value: Any) -> int | None:
    numeric_value = _parse_numeric(value)
    if numeric_value is None:
        return None

    integer_value = int(numeric_value)
    if not math.isclose(numeric_value, float(integer_value), rel_tol=0.0, abs_tol=1e-9):
        return None
    if 1 <= integer_value <= 5:
        return integer_value
    return None


def _parse_date_iso(value: Any) -> str | None:
    """Intenta convertir fechas a formato ISO YYYY-MM-DD."""
    if _is_missing(value):
        return None

    parsed_date = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed_date):
        parsed_date = pd.to_datetime(value, errors="coerce", dayfirst=True)
    if pd.isna(parsed_date):
        return None

    return parsed_date.date().isoformat()


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        result = pd.isna(value)
    except Exception:
        return False
    try:
        return bool(result)
    except ValueError:
        return False
