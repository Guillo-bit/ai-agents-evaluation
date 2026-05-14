"""Ingesta, normalizacion y persistencia idempotente de feedback."""

from __future__ import annotations

import hashlib
import io
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

from .config import DATA_DIR
from .data_setup import ensure_sample_data_files

UNIFIED_COLUMNS = [
    "text",
    "rating",
    "date",
    "source_name",
    "source_type",
    "hash",
    "nps",
    "csat",
    "llegada",
    "ces",
]

_VALID_SOURCE_TYPES = {"WEB", "SURVEY"}

_LLEGADA_MAP = {
    "muyrapida": 5,
    "rapida": 4,
    "atiempo": 4,
    "puntual": 4,
    "entiempo": 4,
    "normal": 3,
    "regular": 3,
    "condemora": 2,
    "demora": 2,
    "lenta": 2,
    "muylenta": 1,
    "tarde": 1,
}


def load_table(file_obj: Any, file_name: str) -> pd.DataFrame:
    """Carga una tabla CSV/Excel desde un objeto archivo o ruta."""
    extension = Path(file_name).suffix.lower()

    source: Any
    if file_obj is None:
        source = file_name
    else:
        source = file_obj

    if extension == ".csv":
        return _load_csv_with_fallback(source)
    if extension in {".xls", ".xlsx"}:
        _rewind_if_possible(source)
        return pd.read_excel(source)

    raise ValueError(f"Formato no soportado: {extension}. Use CSV o Excel.")


def normalize_web_reviews(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Normaliza reviews web al esquema unified_feedback."""
    mapping_norm = _normalize_mapping(mapping)
    text_col = _resolve_column_name(
        df,
        mapping_norm,
        "text",
        aliases=("comentario", "comment", "review", "opinion", "texto"),
        required=True,
    )
    rating_col = _resolve_column_name(
        df,
        mapping_norm,
        "rating",
        aliases=("calificacion", "score", "puntuacion", "stars"),
    )
    date_col = _resolve_column_name(
        df,
        mapping_norm,
        "date",
        aliases=("fecha", "created_at", "timestamp"),
        required=True,
    )
    source_col = _resolve_column_name(
        df,
        mapping_norm,
        "source_name",
        aliases=("source", "fuente", "plataforma", "canal"),
    )

    normalized = pd.DataFrame(index=df.index)
    normalized["text"] = _clean_text(df[text_col])
    normalized["rating"] = _to_numeric(df[rating_col]) if rating_col else pd.NA
    normalized["date"] = _to_iso_date(df[date_col])
    normalized["source_name"] = _resolve_source_name(
        df=df,
        source_col=source_col,
        mapping_norm=mapping_norm,
        default_value="web",
    )
    normalized["source_type"] = "WEB"
    normalized["nps"] = pd.NA
    normalized["csat"] = pd.NA
    normalized["llegada"] = pd.NA
    normalized["ces"] = pd.NA

    normalized = _drop_invalid_rows(normalized)
    normalized["hash"] = normalized.apply(
        lambda row: compute_hash(row["text"], row["date"]), axis=1
    )
    normalized = normalized[UNIFIED_COLUMNS].sort_values("date").reset_index(drop=True)
    return normalized


def normalize_surveys(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Normaliza encuestas internas al esquema unified_feedback."""
    mapping_norm = _normalize_mapping(mapping)
    text_col = _resolve_column_name(
        df,
        mapping_norm,
        "text",
        aliases=("comentario", "comment", "feedback", "opinion", "texto"),
        required=True,
    )
    date_col = _resolve_column_name(
        df,
        mapping_norm,
        "date",
        aliases=("fecha", "created_at", "timestamp"),
        required=True,
    )
    nps_col = _resolve_column_name(df, mapping_norm, "nps", aliases=("net_promoter_score",))
    csat_col = _resolve_column_name(df, mapping_norm, "csat", aliases=("satisfaccion",))
    llegada_col = _resolve_column_name(df, mapping_norm, "llegada", aliases=("arrival",))
    ces_col = _resolve_column_name(df, mapping_norm, "ces", aliases=("effort",))
    rating_col = _resolve_column_name(
        df,
        mapping_norm,
        "rating",
        aliases=("calificacion", "score", "puntuacion"),
    )
    source_col = _resolve_column_name(
        df,
        mapping_norm,
        "source_name",
        aliases=("source", "fuente", "origen", "canal"),
    )

    normalized = pd.DataFrame(index=df.index)
    normalized["text"] = _clean_text(df[text_col])
    normalized["date"] = _to_iso_date(df[date_col])

    nps = _to_numeric(df[nps_col]) if nps_col else pd.Series(pd.NA, index=df.index)
    csat = _to_numeric(df[csat_col]) if csat_col else pd.Series(pd.NA, index=df.index)
    llegada = _to_numeric_llegada(df[llegada_col]) if llegada_col else pd.Series(pd.NA, index=df.index)
    ces = _to_numeric(df[ces_col]) if ces_col else pd.Series(pd.NA, index=df.index)

    if rating_col:
        rating = _to_numeric(df[rating_col])
    else:
        rating = csat.combine_first(nps)

    if ces_col:
        ces = ces.combine_first(csat).combine_first(llegada)
    else:
        ces = csat.combine_first(llegada)

    normalized["rating"] = rating
    normalized["source_name"] = _resolve_source_name(
        df=df,
        source_col=source_col,
        mapping_norm=mapping_norm,
        default_value="internal_survey",
    )
    normalized["source_type"] = "SURVEY"
    normalized["nps"] = nps
    normalized["csat"] = csat
    normalized["llegada"] = llegada
    normalized["ces"] = ces

    normalized = _drop_invalid_rows(normalized)
    normalized["hash"] = normalized.apply(
        lambda row: compute_hash(row["text"], row["date"]), axis=1
    )
    normalized = normalized[UNIFIED_COLUMNS].sort_values("date").reset_index(drop=True)
    return normalized


def compute_hash(text: Any, date: Any) -> str:
    """Calcula hash md5(text+date) para idempotencia."""
    text_value = "" if text is None else str(text).strip()
    date_value = "" if date is None else str(date).strip()
    payload = f"{text_value}{date_value}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def insert_unified_feedback(
    conn: sqlite3.Connection, normalized_df: pd.DataFrame
) -> dict[str, int]:
    """Inserta feedback normalizado con INSERT OR IGNORE para evitar duplicados."""
    result = {"inserted": 0, "duplicates": 0, "errors": 0}
    if normalized_df is None or normalized_df.empty:
        return result

    columns = UNIFIED_COLUMNS
    insert_sql = """
        INSERT OR IGNORE INTO unified_feedback
        (text, rating, date, source_name, source_type, hash, nps, csat, llegada, ces)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    cursor = conn.cursor()

    for record in normalized_df.to_dict(orient="records"):
        try:
            payload = _build_insert_payload(record, columns)
        except Exception:
            result["errors"] += 1
            continue

        if payload is None:
            result["errors"] += 1
            continue

        cursor.execute(insert_sql, payload)
        if cursor.rowcount == 1:
            result["inserted"] += 1
        else:
            result["duplicates"] += 1

    conn.commit()
    return result


def load_sample_reviews_df() -> pd.DataFrame:
    """Carga el CSV de ejemplo de reviews web desde data/."""
    ensure_sample_data_files()
    path = Path(DATA_DIR) / "web_reviews_sample.csv"
    return pd.read_csv(path)


def load_sample_surveys_df() -> pd.DataFrame:
    """Carga el CSV de ejemplo de encuestas internas desde data/."""
    ensure_sample_data_files()
    path = Path(DATA_DIR) / "internal_surveys_sample.csv"
    return pd.read_csv(path)


def _load_csv_with_fallback(source: Any) -> pd.DataFrame:
    encodings = ("utf-8-sig", "utf-8", "latin-1")
    last_error: Exception | None = None

    for encoding in encodings:
        try:
            _rewind_if_possible(source)
            return pd.read_csv(source, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except TypeError:
            if isinstance(source, (bytes, bytearray)):
                return pd.read_csv(io.BytesIO(source), encoding=encoding)
            raise

    if last_error:
        raise last_error
    raise ValueError("No se pudo cargar CSV con los encodings soportados.")


def _normalize_mapping(mapping: dict | None) -> dict[str, Any]:
    if not mapping:
        return {}
    return {str(key).strip().lower(): value for key, value in mapping.items()}


def _tokenize(text: Any) -> str:
    ascii_text = unicodedata.normalize("NFKD", str(text or ""))
    ascii_text = ascii_text.encode("ascii", "ignore").decode("ascii")
    return "".join(ch for ch in ascii_text.lower() if ch.isalnum())


def _column_lookup(df: pd.DataFrame) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for col in df.columns:
        lookup[_tokenize(col)] = col
    return lookup


def _resolve_column_name(
    df: pd.DataFrame,
    mapping_norm: dict[str, Any],
    key: str,
    aliases: tuple[str, ...] = (),
    required: bool = False,
) -> str | None:
    lookup = _column_lookup(df)

    keys_to_check = [key, *aliases]
    for mapping_key in keys_to_check:
        raw_value = mapping_norm.get(mapping_key.lower())
        if raw_value is None:
            continue
        value = str(raw_value).strip()
        if value in df.columns:
            return value
        candidate = lookup.get(_tokenize(value))
        if candidate:
            return candidate

    for candidate in keys_to_check:
        if candidate in df.columns:
            return candidate
        resolved = lookup.get(_tokenize(candidate))
        if resolved:
            return resolved

    if required:
        names = ", ".join(keys_to_check)
        raise ValueError(f"No se encontro columna requerida para: {names}")

    return None


def _rewind_if_possible(file_obj: Any) -> None:
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)


def _clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def _to_iso_date(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    return parsed.dt.strftime("%Y-%m-%d")


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _to_numeric_llegada(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    text_tokens = series.fillna("").astype(str).map(_tokenize)
    mapped = text_tokens.map(_LLEGADA_MAP)
    values = numeric.combine_first(mapped)
    return values.where((values >= 1) & (values <= 5))


def _resolve_source_name(
    df: pd.DataFrame,
    source_col: str | None,
    mapping_norm: dict[str, Any],
    default_value: str,
) -> pd.Series:
    if source_col:
        source = df[source_col].fillna("").astype(str).str.strip()
        return source.mask(source == "", default_value)

    mapped_default = mapping_norm.get("source_name")
    if mapped_default is not None and str(mapped_default).strip():
        return pd.Series(str(mapped_default).strip(), index=df.index)

    return pd.Series(default_value, index=df.index)


def _drop_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df.copy()
    filtered = filtered[filtered["text"] != ""]
    filtered = filtered[filtered["date"].notna()]
    filtered = filtered.sort_values("date")
    return filtered.reset_index(drop=True)


def _to_nullable(value: Any) -> Any:
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass

    if isinstance(value, str):
        value = value.strip()
        return value or None

    if isinstance(value, float) and value.is_integer():
        return int(value)

    return value


def _build_insert_payload(record: dict[str, Any], columns: list[str]) -> tuple[Any, ...] | None:
    source_type = str(record.get("source_type", "")).strip().upper()
    if source_type not in _VALID_SOURCE_TYPES:
        return None

    text_value = str(record.get("text", "")).strip()
    date_value = str(record.get("date", "")).strip()
    if not text_value or not date_value:
        return None

    source_name = str(record.get("source_name", "")).strip() or source_type.lower()
    record_hash = str(record.get("hash", "")).strip() or compute_hash(text_value, date_value)

    sanitized = dict(record)
    sanitized["text"] = text_value
    sanitized["date"] = date_value
    sanitized["source_name"] = source_name
    sanitized["source_type"] = source_type
    sanitized["hash"] = record_hash

    return tuple(_to_nullable(sanitized.get(col)) for col in columns)
