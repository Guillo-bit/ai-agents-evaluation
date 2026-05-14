"""ETL module: load, validate, clean and transform review/survey data."""
from __future__ import annotations

import logging
import io
import pandas as pd

logger = logging.getLogger("app")


# ---------------------------------------------------------------------------
# File reading helpers
# ---------------------------------------------------------------------------

def _detect_delimiter(raw_bytes: bytes) -> str:
    """Detect CSV delimiter (comma or semicolon) from first two lines."""
    try:
        head = raw_bytes[:4096].decode("utf-8", errors="replace")
        first_lines = head.split("\n")[:2]
        text = "\n".join(first_lines)
        semicolons = text.count(";")
        commas = text.count(",")
        delimiter = ";" if semicolons > commas else ","
        logger.info("Detected delimiter: '%s' (commas=%d, semicolons=%d)", delimiter, commas, semicolons)
        return delimiter
    except Exception:
        logger.warning("Could not detect delimiter, defaulting to ','")
        return ","


def read_file(uploaded_file) -> pd.DataFrame | None:
    """Read a CSV or Excel file and return a DataFrame, or None on failure."""
    name = getattr(uploaded_file, "name", "unknown")
    try:
        raw = uploaded_file.read()
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)

        if name.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(raw), engine="openpyxl")
            logger.info("Read Excel file '%s': %d rows", name, len(df))
            return df

        # CSV
        delimiter = _detect_delimiter(raw)
        df = pd.read_csv(io.BytesIO(raw), sep=delimiter, encoding="utf-8", on_bad_lines="warn")
        logger.info("Read CSV file '%s' with delimiter '%s': %d rows", name, delimiter, len(df))
        return df
    except Exception as exc:
        logger.error("Failed to read file '%s': %s", name, exc)
        return None


def load_sample(path: str) -> pd.DataFrame:
    """Load a sample CSV from disk."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
        delimiter = _detect_delimiter(raw)
        return pd.read_csv(path, sep=delimiter, encoding="utf-8")
    except Exception as exc:
        logger.error("Failed to load sample '%s': %s", path, exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Cleaning / transformation
# ---------------------------------------------------------------------------

def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise and validate the reviews DataFrame."""
    df = df.copy()

    # Normalise column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Check required columns
    for col in ("review_text", "rating"):
        if col not in df.columns:
            logger.warning("Missing column '%s' in reviews", col)

    # Drop exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    dropped = before - len(df)
    if dropped:
        logger.info("Dropped %d duplicate review rows", dropped)

    # rating → numeric, out-of-range → NaN
    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
        invalid_mask = ~df["rating"].between(1, 5) & df["rating"].notna()
        n_invalid = invalid_mask.sum()
        if n_invalid:
            logger.warning("Set %d out-of-range ratings to NULL", n_invalid)
            df.loc[invalid_mask, "rating"] = None

    # Trim strings
    for col in ("review_text", "source", "language"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({"nan": None, "None": None, "": None})

    return df


def clean_surveys(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise and validate the surveys DataFrame."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    before = len(df)
    df = df.drop_duplicates()
    dropped = before - len(df)
    if dropped:
        logger.info("Dropped %d duplicate survey rows", dropped)

    score_ranges = {
        "nps_score": (0, 10),
        "csat_score": (1, 5),
        "ces_score": (1, 5),
        "arrival_score": (1, 5),
    }

    for col, (lo, hi) in score_ranges.items():
        if col not in df.columns:
            logger.warning("Missing column '%s' in surveys", col)
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        invalid_mask = ~df[col].between(lo, hi) & df[col].notna()
        n_invalid = int(invalid_mask.sum())
        if n_invalid:
            logger.warning("Set %d out-of-range values in '%s' to NULL", n_invalid, col)
            df.loc[invalid_mask, col] = None

    return df
