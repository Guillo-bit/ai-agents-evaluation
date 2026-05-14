"""Data ingestion and manual mapping helpers."""

from __future__ import annotations

import hashlib
from io import BytesIO
from typing import Any

import pandas as pd

from hotel_analytics.database import (
    insert_unified_feedback,
    load_unified_dataframe,
    upsert_survey_metrics,
)


def read_uploaded_file(uploaded_file: Any) -> pd.DataFrame:
    """Read a CSV or Excel file from a Streamlit uploader-like object."""
    file_name = str(getattr(uploaded_file, "name", "") or "").lower()
    raw = _read_uploaded_bytes(uploaded_file)

    if file_name.endswith(".csv"):
        dataframe = _read_csv_bytes(raw)
    elif file_name.endswith((".xlsx", ".xls", ".xlsm")):
        dataframe = pd.read_excel(BytesIO(raw))
    else:
        dataframe = _try_read_unknown(raw)

    dataframe.columns = [str(col).strip() for col in dataframe.columns]
    return dataframe


def normalize_date(value: Any) -> str | None:
    """Normalize a date-like value to YYYY-MM-DD."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None

    if isinstance(value, str):
        text = value.strip()
        if len(text) == 10 and text[4] == "-" and text[7] == "-":
            parsed_iso = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
            if not pd.isna(parsed_iso):
                return parsed_iso.date().isoformat()
        parsed = pd.to_datetime(text, errors="coerce")
        if pd.isna(parsed):
            parsed = pd.to_datetime(text, errors="coerce", dayfirst=True)
    else:
        parsed = pd.to_datetime(value, errors="coerce")

    if pd.isna(parsed):
        return None
    if isinstance(parsed, pd.Timestamp) and parsed.tz is not None:
        parsed = parsed.tz_convert("UTC").tz_localize(None)
    return parsed.date().isoformat()


def normalize_numeric(value: Any) -> float | None:
    """Normalize numeric-like values to float."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text:
        return None
    if text.lower() in {"nan", "none", "null", "na", "n/a"}:
        return None

    text = text.replace("%", "").replace(" ", "")
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    else:
        text = text.replace(",", ".")

    try:
        return float(text)
    except ValueError:
        return None


def prepare_web_records(
    df: pd.DataFrame,
    mapping: dict[str, str],
    source_name_default: str = "WEB",
) -> pd.DataFrame:
    """Prepare normalized WEB records for unified persistence."""
    source_raw = _get_series(df, mapping, "fuente", source_name_default)
    date_raw = _get_series(df, mapping, "fecha")
    rating_raw = _get_series(df, mapping, "calificacion")
    text_raw = _get_series(df, mapping, "comentario")

    prepared = pd.DataFrame(index=df.index)
    prepared["text"] = text_raw.map(_clean_text)
    prepared["date"] = date_raw.map(normalize_date)
    prepared["rating"] = rating_raw.map(normalize_numeric)
    prepared["source_name"] = source_raw.map(
        lambda value: _clean_text(value) or source_name_default
    )
    prepared["source_type"] = "WEB"

    valid_mask = prepared["text"].ne("") & prepared["date"].notna()
    prepared = prepared.loc[valid_mask].copy()
    if prepared.empty:
        return pd.DataFrame(
            columns=["text", "rating", "date", "source_name", "source_type", "hash"]
        )

    prepared["_order"] = prepared.index
    prepared = prepared.sort_values(["date", "_order"], ascending=[True, True], kind="stable")
    prepared = prepared.drop(columns="_order")
    prepared["hash"] = prepared.apply(
        lambda row: _build_hash(str(row["text"]), str(row["date"])),
        axis=1,
    )
    prepared["rating"] = _noneify(prepared["rating"])
    return prepared.reset_index(drop=True)


def prepare_survey_records(
    df: pd.DataFrame,
    mapping: dict[str, str],
    source_name_default: str = "SURVEY",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare SURVEY unified records and survey metrics rows."""
    source_raw = _get_series(df, mapping, "id", source_name_default)
    date_raw = _get_series(df, mapping, "fecha")
    text_raw = _get_series(df, mapping, "comentario")
    nps_raw = _get_series(df, mapping, "nps")
    csat_raw = _get_series(df, mapping, "csat")
    llegada_raw = _get_series(df, mapping, "llegada")

    prepared = pd.DataFrame(index=df.index)
    prepared["text"] = text_raw.map(_clean_text)
    prepared["date"] = date_raw.map(normalize_date)
    prepared["nps"] = nps_raw.map(normalize_numeric)
    prepared["csat"] = csat_raw.map(normalize_numeric)
    prepared["llegada"] = llegada_raw.map(normalize_numeric)
    prepared["ces"] = prepared["llegada"]
    prepared["rating"] = prepared.apply(
        lambda row: _derive_survey_rating(
            csat=row["csat"],
            llegada=row["llegada"],
            nps=row["nps"],
        ),
        axis=1,
    )
    prepared["source_name"] = source_raw.map(
        lambda value: _clean_text(value) or source_name_default
    )
    prepared["source_type"] = "SURVEY"

    valid_mask = prepared["text"].ne("") & prepared["date"].notna()
    prepared = prepared.loc[valid_mask].copy()
    if prepared.empty:
        empty_unified = pd.DataFrame(
            columns=["text", "rating", "date", "source_name", "source_type", "hash"]
        )
        empty_metrics = pd.DataFrame(columns=["hash", "nps", "csat", "llegada", "ces"])
        return empty_unified, empty_metrics

    prepared["_order"] = prepared.index
    prepared = prepared.sort_values(["date", "_order"], ascending=[True, True], kind="stable")
    prepared = prepared.drop(columns="_order")
    prepared["hash"] = prepared.apply(
        lambda row: _build_hash(str(row["text"]), str(row["date"])),
        axis=1,
    )

    prepared["rating"] = _noneify(prepared["rating"])
    prepared["nps"] = _noneify(prepared["nps"])
    prepared["csat"] = _noneify(prepared["csat"])
    prepared["llegada"] = _noneify(prepared["llegada"])
    prepared["ces"] = _noneify(prepared["ces"])

    unified_df = prepared[
        ["text", "rating", "date", "source_name", "source_type", "hash"]
    ].reset_index(drop=True)
    metrics_df = prepared[["hash", "nps", "csat", "llegada", "ces"]].reset_index(drop=True)
    return unified_df, metrics_df


def ingest_web_dataframe(
    df: pd.DataFrame,
    mapping: dict[str, str],
    db_path: str | None = None,
) -> dict[str, int]:
    """Ingest a mapped WEB dataframe into unified_feedback."""
    total_read = int(len(df.index))
    prepared = prepare_web_records(df=df, mapping=mapping)
    valid_rows = int(len(prepared.index))

    inserted = 0
    if valid_rows > 0:
        inserted = int(
            insert_unified_feedback(
                prepared.to_dict(orient="records"),
                db_path=db_path,
            )
        )

    duplicated = max(valid_rows - inserted, 0)
    return {
        "total_leidos": total_read,
        "validos": valid_rows,
        "insertados": inserted,
        "duplicados": duplicated,
    }


def ingest_survey_dataframe(
    df: pd.DataFrame,
    mapping: dict[str, str],
    db_path: str | None = None,
) -> dict[str, int]:
    """Ingest a mapped SURVEY dataframe and upsert survey_metrics."""
    total_read = int(len(df.index))
    unified_df, metrics_df = prepare_survey_records(df=df, mapping=mapping)
    valid_rows = int(len(unified_df.index))

    inserted = 0
    if valid_rows > 0:
        inserted = int(
            insert_unified_feedback(
                unified_df.to_dict(orient="records"),
                db_path=db_path,
            )
        )
        _upsert_survey_metrics_from_hash(metrics_df=metrics_df, db_path=db_path)

    duplicated = max(valid_rows - inserted, 0)
    return {
        "total_leidos": total_read,
        "validos": valid_rows,
        "insertados": inserted,
        "duplicados": duplicated,
    }


def _upsert_survey_metrics_from_hash(
    metrics_df: pd.DataFrame,
    db_path: str | None = None,
) -> None:
    """Resolve unified ids by hash and upsert survey metrics."""
    if metrics_df.empty:
        return

    unified_df = load_unified_dataframe(db_path=db_path)
    if unified_df.empty or "hash" not in unified_df.columns:
        return

    resolver = unified_df[["id", "hash"]].copy()
    merged = metrics_df.merge(resolver, on="hash", how="left")
    merged = merged.dropna(subset=["id"]).copy()
    if merged.empty:
        return

    merged["unified_id"] = merged["id"].astype(int)
    merged = merged.sort_values("unified_id", kind="stable")
    merged = merged.drop_duplicates(subset=["unified_id"], keep="last")

    payload: list[dict[str, Any]] = []
    for row in merged.to_dict(orient="records"):
        payload.append(
            {
                "unified_id": int(row["unified_id"]),
                "nps": _to_optional_float(row.get("nps")),
                "csat": _to_optional_float(row.get("csat")),
                "llegada": _to_optional_float(row.get("llegada")),
                "ces": _to_optional_float(row.get("ces")),
            }
        )

    if payload:
        upsert_survey_metrics(payload, db_path=db_path)


def _read_uploaded_bytes(uploaded_file: Any) -> bytes:
    """Read raw bytes from uploader-like objects or bytes inputs."""
    if isinstance(uploaded_file, (bytes, bytearray)):
        raw = bytes(uploaded_file)
    elif hasattr(uploaded_file, "getvalue"):
        raw = uploaded_file.getvalue()
    elif hasattr(uploaded_file, "read"):
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        raw = uploaded_file.read()
    else:
        raise ValueError("uploaded_file must provide bytes or a read/getvalue method")

    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    if not isinstance(raw, (bytes, bytearray)):
        raise ValueError("uploaded_file content could not be read as bytes")

    raw_bytes = bytes(raw)
    if not raw_bytes:
        raise ValueError("uploaded_file is empty")
    return raw_bytes


def _read_csv_bytes(raw: bytes) -> pd.DataFrame:
    """Parse CSV bytes trying common encodings."""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(BytesIO(raw), encoding=encoding)
        except Exception as error:  # pragma: no cover
            last_error = error

    if last_error is not None:
        raise ValueError("could not parse CSV file") from last_error
    raise ValueError("could not parse CSV file")


def _try_read_unknown(raw: bytes) -> pd.DataFrame:
    """Try CSV first then Excel when extension is missing."""
    try:
        return _read_csv_bytes(raw)
    except ValueError:
        try:
            return pd.read_excel(BytesIO(raw))
        except Exception as error:
            raise ValueError("unsupported file format, expected CSV or Excel") from error


def _normalize_mapping(mapping: dict[str, str]) -> dict[str, str]:
    """Normalize manual mapping keys for case-insensitive lookups."""
    normalized: dict[str, str] = {}
    for key, value in mapping.items():
        if value is None:
            continue
        key_norm = str(key).strip().lower()
        value_norm = str(value).strip()
        if key_norm and value_norm:
            normalized[key_norm] = value_norm
    return normalized


def _resolve_column(df: pd.DataFrame, mapping: dict[str, str], key: str) -> str | None:
    """Resolve mapped DataFrame column name by key."""
    normalized_mapping = _normalize_mapping(mapping)
    candidate = normalized_mapping.get(key.lower())
    if not candidate:
        return None
    if candidate in df.columns:
        return candidate

    lowercase_columns = {str(col).lower(): str(col) for col in df.columns}
    return lowercase_columns.get(candidate.lower())


def _get_series(
    df: pd.DataFrame,
    mapping: dict[str, str],
    key: str,
    default_value: Any = None,
) -> pd.Series:
    """Return a mapped series or a default-valued series."""
    column = _resolve_column(df, mapping, key)
    if column is None:
        return pd.Series([default_value] * len(df.index), index=df.index, dtype=object)
    return df[column]


def _clean_text(value: Any) -> str:
    """Normalize text values and remove placeholders."""
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def _build_hash(text: str, date: str) -> str:
    """Build md5 hash from text and date."""
    return hashlib.md5(f"{text}{date}".encode("utf-8")).hexdigest()


def _derive_survey_rating(csat: Any, llegada: Any, nps: Any) -> float | None:
    """Derive survey rating with priority CSAT > Llegada > NPS."""
    csat_value = _to_optional_float(csat)
    if csat_value is not None:
        return csat_value

    llegada_value = _to_optional_float(llegada)
    if llegada_value is not None:
        return llegada_value

    nps_value = _to_optional_float(nps)
    if nps_value is None:
        return None
    return _nps_to_five_scale(nps_value)


def _nps_to_five_scale(nps_value: float) -> float:
    """Convert NPS from 0-10 to approximate 1-5 scale."""
    bounded = min(max(nps_value, 0.0), 10.0)
    return 1.0 + (bounded / 10.0) * 4.0


def _noneify(series: pd.Series) -> pd.Series:
    """Convert NaN values in a series to None."""
    as_object = series.astype(object)
    return as_object.where(pd.notna(as_object), None)


def _to_optional_float(value: Any) -> float | None:
    """Convert scalar values to optional float."""
    numeric = normalize_numeric(value)
    return numeric if numeric is not None else None


__all__ = [
    "read_uploaded_file",
    "normalize_date",
    "normalize_numeric",
    "prepare_web_records",
    "prepare_survey_records",
    "ingest_web_dataframe",
    "ingest_survey_dataframe",
]
