"""Data ingestion helpers for tabular WEB and SURVEY datasets."""

from __future__ import annotations

from numbers import Real
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from . import db
from .db import PathLike


def _require_mapping_keys(
    mapping: Mapping[str, Any], required_keys: Iterable[str]
) -> dict[str, Any]:
    """Validate mapping keys and return normalized lookup values."""
    normalized: dict[str, Any] = {}
    for key in required_keys:
        if key not in mapping:
            raise KeyError(f"Missing required mapping key: '{key}'")
        value = mapping[key]
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"Mapping key '{key}' must reference a valid column.")
        normalized[key] = value
    return normalized


def _get_series(df: pd.DataFrame, column_ref: Any) -> pd.Series:
    """Return a DataFrame column by label or integer position."""
    if isinstance(column_ref, int):
        if column_ref < 0 or column_ref >= len(df.columns):
            raise KeyError(f"Column index out of range: {column_ref}")
        return df.iloc[:, column_ref]

    column_name = str(column_ref)
    if column_name not in df.columns:
        raise KeyError(f"Column '{column_name}' not found in dataset.")
    return df[column_name]


def _clean_text(value: Any) -> str:
    """Normalize free text by trimming and collapsing whitespace."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    text = str(value).strip()
    if not text:
        return ""
    return " ".join(text.split())


def _to_iso_date(value: Any) -> str | None:
    """Convert date-like values to YYYY-MM-DD."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass

    parsed: pd.Timestamp | None
    if isinstance(value, pd.Timestamp):
        parsed = value
    elif isinstance(value, Real) and not isinstance(value, bool):
        # Excel serial date numbers.
        parsed = pd.Timestamp("1899-12-30") + pd.to_timedelta(float(value), unit="D")
    else:
        text = _clean_text(value)
        if not text:
            return None
        parsed = pd.to_datetime(text, errors="coerce")
        if pd.isna(parsed):
            parsed = pd.to_datetime(text, errors="coerce", dayfirst=True)

    if parsed is None or pd.isna(parsed):
        return None

    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert("UTC").tz_localize(None)
    return parsed.date().isoformat()


def _to_float(
    value: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | None:
    """Convert numeric-like values to float with optional bounds."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass

    number: float
    if isinstance(value, Real) and not isinstance(value, bool):
        number = float(value)
    else:
        text = _clean_text(value)
        if not text:
            return None
        text = text.replace("%", "")
        if "," in text and "." not in text:
            text = text.replace(",", ".")
        elif "," in text and "." in text:
            text = text.replace(",", "")
        try:
            number = float(text)
        except ValueError:
            return None

    if min_value is not None and number < min_value:
        return None
    if max_value is not None and number > max_value:
        return None
    return number


def read_tabular_file(file_or_path: Any) -> pd.DataFrame:
    """Read CSV or Excel (.xlsx/.xls) into a DataFrame."""

    def _read_csv(target: Any) -> pd.DataFrame:
        return pd.read_csv(target)

    def _read_excel(target: Any) -> pd.DataFrame:
        return pd.read_excel(target)

    def _reset_stream(target: Any) -> None:
        seek = getattr(target, "seek", None)
        if callable(seek):
            seek(0)

    if isinstance(file_or_path, (str, Path)):
        path = Path(file_or_path)
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return _read_csv(path)
        if suffix in {".xlsx", ".xls"}:
            return _read_excel(path)
        raise ValueError(f"Unsupported file extension: '{suffix}'")

    file_name = Path(str(getattr(file_or_path, "name", "")))
    suffix = file_name.suffix.lower()
    if suffix == ".csv":
        _reset_stream(file_or_path)
        return _read_csv(file_or_path)
    if suffix in {".xlsx", ".xls"}:
        _reset_stream(file_or_path)
        return _read_excel(file_or_path)

    errors: list[Exception] = []
    for reader in (_read_csv, _read_excel):
        _reset_stream(file_or_path)
        try:
            return reader(file_or_path)
        except Exception as exc:  # pragma: no cover - fallback path.
            errors.append(exc)

    error_message = "Unsupported tabular file. Use CSV, XLSX, or XLS."
    if errors:
        raise ValueError(error_message) from errors[-1]
    raise ValueError(error_message)


def normalize_web_reviews(
    df: pd.DataFrame, mapping: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Normalize WEB review records to the unified schema."""
    resolved = _require_mapping_keys(
        mapping, required_keys=("source", "author", "date", "rating", "text")
    )

    source_series = _get_series(df, resolved["source"])
    author_series = _get_series(df, resolved["author"])
    date_series = _get_series(df, resolved["date"])
    rating_series = _get_series(df, resolved["rating"])
    text_series = _get_series(df, resolved["text"])

    normalized: list[dict[str, Any]] = []
    for source, author, raw_date, raw_rating, raw_text in zip(
        source_series, author_series, date_series, rating_series, text_series
    ):
        text = _clean_text(raw_text)
        date_value = _to_iso_date(raw_date)
        if not text or not date_value:
            continue

        source_name = _clean_text(source) or _clean_text(author) or None
        normalized.append(
            {
                "text": text,
                "rating": _to_float(raw_rating),
                "date": date_value,
                "source_name": source_name,
                "source_type": "WEB",
            }
        )

    normalized.sort(key=lambda row: (row["date"], row.get("source_name") or ""))
    return normalized


def normalize_surveys(
    df: pd.DataFrame, mapping: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize SURVEY rows to unified feedback and survey_metrics payloads."""
    resolved = _require_mapping_keys(
        mapping, required_keys=("id", "date", "nps", "csat", "arrival", "text")
    )

    id_series = _get_series(df, resolved["id"])
    date_series = _get_series(df, resolved["date"])
    nps_series = _get_series(df, resolved["nps"])
    csat_series = _get_series(df, resolved["csat"])
    arrival_series = _get_series(df, resolved["arrival"])
    text_series = _get_series(df, resolved["text"])

    unified_rows: list[dict[str, Any]] = []
    survey_metrics_rows: list[dict[str, Any]] = []

    for source_id, raw_date, raw_nps, raw_csat, raw_arrival, raw_text in zip(
        id_series, date_series, nps_series, csat_series, arrival_series, text_series
    ):
        source_name = _clean_text(source_id)
        date_value = _to_iso_date(raw_date)
        if not source_name or not date_value:
            continue

        nps = _to_float(raw_nps, min_value=0, max_value=10)
        csat = _to_float(raw_csat, min_value=1, max_value=5)
        llegada = _to_float(raw_arrival, min_value=1, max_value=5)
        ces = llegada

        text = _clean_text(raw_text)
        if text:
            unified_rows.append(
                {
                    "text": text,
                    "rating": csat,
                    "date": date_value,
                    "source_name": source_name,
                    "source_type": "SURVEY",
                }
            )

        survey_metrics_rows.append(
            {
                "source_name": source_name,
                "date": date_value,
                "nps": nps,
                "csat": csat,
                "llegada": llegada,
                "ces": ces,
            }
        )

    unified_rows.sort(key=lambda row: (row["date"], row["source_name"]))
    survey_metrics_rows.sort(key=lambda row: (row["date"], row["source_name"]))
    return unified_rows, survey_metrics_rows


def ingest_web_data(db_path: PathLike, records: Iterable[Mapping[str, Any]]) -> int:
    """Insert WEB unified records idempotently into SQLite."""
    db.init_db(db_path)
    ordered_records = sorted(
        list(records),
        key=lambda row: (str(row.get("date", "")), str(row.get("source_name", ""))),
    )
    return db.insert_unified_feedback_batch(db_path, ordered_records)


def ingest_survey_data(
    db_path: PathLike,
    unified_records: Iterable[Mapping[str, Any]],
    survey_metrics_records: Iterable[Mapping[str, Any]],
) -> int:
    """Insert SURVEY unified rows and upsert linked survey metrics."""
    db.init_db(db_path)

    ordered_unified = sorted(
        list(unified_records),
        key=lambda row: (str(row.get("date", "")), str(row.get("source_name", ""))),
    )
    inserted_unified = db.insert_unified_feedback_batch(db_path, ordered_unified)

    ordered_metrics = sorted(
        list(survey_metrics_records),
        key=lambda row: (str(row.get("date", "")), str(row.get("source_name", ""))),
    )
    keys = [
        (str(row.get("source_name", "")).strip(), str(row.get("date", "")).strip())
        for row in ordered_metrics
        if str(row.get("source_name", "")).strip()
        and str(row.get("date", "")).strip()
    ]
    if not keys:
        return inserted_unified

    unified_ids = db.fetch_unified_ids_by_source_and_date(
        db_path, source_type="SURVEY", keys=keys
    )

    upsert_rows: list[dict[str, Any]] = []
    for row in ordered_metrics:
        source_name = str(row.get("source_name", "")).strip()
        date_value = str(row.get("date", "")).strip()
        if not source_name or not date_value:
            continue

        unified_id = unified_ids.get((source_name, date_value))
        if unified_id is None:
            continue

        upsert_rows.append(
            {
                "unified_id": unified_id,
                "nps": row.get("nps"),
                "csat": row.get("csat"),
                "llegada": row.get("llegada"),
                "ces": row.get("ces"),
            }
        )

    if upsert_rows:
        db.upsert_survey_metrics_batch(db_path, upsert_rows)

    return inserted_unified
