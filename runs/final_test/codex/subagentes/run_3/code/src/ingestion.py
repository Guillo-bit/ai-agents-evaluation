"""Data normalization and idempotent ingestion helpers."""

from __future__ import annotations

import hashlib
import re
from typing import Dict

import pandas as pd
from dateutil import parser as date_parser
from dateutil.parser import ParserError

from .config import MAX_TEXT_LENGTH
from .database import get_connection, init_db

STANDARD_COLUMNS = ["text", "rating", "date", "source_name"]


def _mapped_series(
    df: pd.DataFrame,
    mapping: Dict[str, str],
    key: str,
    *,
    required: bool = True,
    default_value: str | None = None,
) -> pd.Series:
    source_key = mapping.get(key)

    if source_key is None:
        if default_value is not None:
            return pd.Series([default_value] * len(df), index=df.index)
        if required:
            raise KeyError(f"Missing mapping for '{key}'")
        return pd.Series([None] * len(df), index=df.index)

    if source_key in df.columns:
        return df[source_key]

    if required:
        raise KeyError(
            f"Mapped column '{source_key}' for key '{key}' is not present in DataFrame."
        )
    return pd.Series([source_key] * len(df), index=df.index)


def _parse_numeric(series: pd.Series) -> pd.Series:
    def parse_value(value: object) -> float | None:
        if pd.isna(value):
            return None
        if isinstance(value, (int, float)):
            return float(value)

        text = str(value).strip().replace(",", ".")
        if not text:
            return None

        match = re.search(r"-?\d+(?:\.\d+)?", text)
        if not match:
            return None

        try:
            return float(match.group(0))
        except ValueError:
            return None

    return series.apply(parse_value)


def _parse_dates(series: pd.Series) -> pd.Series:
    def parse_date(value: object) -> str | None:
        if pd.isna(value):
            return None

        if isinstance(value, pd.Timestamp):
            return value.date().isoformat()

        text = str(value).strip()
        if not text:
            return None

        fast_parsed = pd.to_datetime(text, errors="coerce", utc=False)
        if pd.notna(fast_parsed):
            return fast_parsed.date().isoformat()

        try:
            return date_parser.parse(text).date().isoformat()
        except (ParserError, ValueError, TypeError, OverflowError):
            return None

    return series.apply(parse_date)


def _clean_text(series: pd.Series) -> pd.Series:
    cleaned = series.fillna("").astype(str).str.strip()
    return cleaned.str.slice(0, MAX_TEXT_LENGTH)


def _compute_hash(text: str, date: str) -> str:
    payload = f"{text}{date}".encode("utf-8")
    return hashlib.md5(payload).hexdigest()


def normalize_web_feedback(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    """Normalize web reviews into the standard schema."""
    text = _clean_text(_mapped_series(df, mapping, "text"))
    rating = _parse_numeric(_mapped_series(df, mapping, "rating"))
    date = _parse_dates(_mapped_series(df, mapping, "date"))
    source_name = _clean_text(
        _mapped_series(
            df,
            mapping,
            "source_name",
            required=False,
            default_value="web_reviews",
        )
    ).replace("", "web_reviews")

    normalized = pd.DataFrame(
        {
            "text": text,
            "rating": rating,
            "date": date,
            "source_name": source_name,
        }
    )

    return normalized[STANDARD_COLUMNS]


def normalize_survey_feedback(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    """Normalize internal surveys into standard schema plus granular metrics."""
    text = _clean_text(_mapped_series(df, mapping, "text"))
    date = _parse_dates(_mapped_series(df, mapping, "date"))
    nps = _parse_numeric(_mapped_series(df, mapping, "nps"))
    csat = _parse_numeric(_mapped_series(df, mapping, "csat"))
    llegada = _parse_numeric(_mapped_series(df, mapping, "llegada", required=False))

    if "rating" in mapping:
        rating = _parse_numeric(_mapped_series(df, mapping, "rating"))
    else:
        rating = csat.copy()
        missing_rating = rating.isna()
        rating.loc[missing_rating] = (nps.loc[missing_rating] / 2.0).round(2)

    source_name = _clean_text(
        _mapped_series(
            df,
            mapping,
            "source_name",
            required=False,
            default_value="internal_survey",
        )
    ).replace("", "internal_survey")

    normalized = pd.DataFrame(
        {
            "text": text,
            "rating": rating,
            "date": date,
            "source_name": source_name,
            "nps": nps,
            "csat": csat,
            "llegada": llegada,
        }
    )

    return normalized


def persist_unified_feedback(
    df_standard: pd.DataFrame, source_type: str
) -> Dict[str, int]:
    """
    Persist normalized feedback idempotently using md5(text + date).

    Returns insert/duplicate counters.
    """
    init_db()

    if df_standard.empty:
        return {"inserted": 0, "duplicates": 0, "skipped": 0}

    working = df_standard.copy()
    if "text" not in working.columns or "date" not in working.columns:
        raise ValueError("df_standard must include at least 'text' and 'date' columns.")

    if "rating" not in working.columns:
        working["rating"] = None
    if "source_name" not in working.columns:
        working["source_name"] = "unknown_source"

    working["text"] = _clean_text(working["text"])
    working["date"] = _parse_dates(working["date"])
    working["rating"] = _parse_numeric(working["rating"])
    working["source_name"] = _clean_text(working["source_name"]).replace("", "unknown_source")

    inserted = 0
    duplicates = 0
    skipped = 0

    connection = get_connection()
    try:
        cursor = connection.cursor()
        for row in working.to_dict(orient="records"):
            text = row["text"]
            date = row["date"]
            rating = row["rating"]
            source_name = row["source_name"] or "unknown_source"

            if not text or not date:
                skipped += 1
                continue

            row_hash = _compute_hash(text, date)

            cursor.execute(
                """
                INSERT OR IGNORE INTO unified_feedback
                (text, rating, date, source_name, source_type, hash)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (text, rating, date, source_name, source_type, row_hash),
            )

            if cursor.rowcount == 0:
                duplicates += 1
                continue

            inserted += 1
            unified_id = cursor.lastrowid

            if source_type.upper() == "SURVEY":
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO survey_metrics (unified_id, nps, csat, llegada)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        unified_id,
                        row.get("nps"),
                        row.get("csat"),
                        row.get("llegada"),
                    ),
                )

        connection.commit()
    finally:
        connection.close()

    return {"inserted": inserted, "duplicates": duplicates, "skipped": skipped}
