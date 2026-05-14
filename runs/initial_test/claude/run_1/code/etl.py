"""ETL module: load, validate, clean and transform hotel review/survey data."""

import logging
import io
import pandas as pd

logger = logging.getLogger("app")


def _detect_delimiter(raw_bytes: bytes) -> str:
    """Detect CSV delimiter (comma or semicolon) from first lines."""
    try:
        head = raw_bytes[:4096].decode("utf-8", errors="replace")
        first_lines = head.split("\n")[:5]
        commas = sum(line.count(",") for line in first_lines)
        semicolons = sum(line.count(";") for line in first_lines)
        delimiter = ";" if semicolons > commas else ","
        logger.info("Detected delimiter: '%s' (commas=%d, semicolons=%d)", delimiter, commas, semicolons)
        return delimiter
    except Exception:
        logger.warning("Delimiter detection failed, defaulting to comma")
        return ","


def load_file(uploaded_file) -> pd.DataFrame:
    """Load a CSV or Excel file into a DataFrame."""
    name = uploaded_file.name.lower()
    raw = uploaded_file.read()
    uploaded_file.seek(0)

    if name.endswith((".xlsx", ".xls")):
        try:
            df = pd.read_excel(io.BytesIO(raw), engine="openpyxl")
            logger.info("Loaded Excel file '%s' with %d rows", uploaded_file.name, len(df))
            return df
        except Exception as e:
            logger.error("Failed to read Excel file '%s': %s", uploaded_file.name, e)
            raise ValueError(f"Error reading Excel file: {e}")

    # CSV
    delimiter = _detect_delimiter(raw)
    try:
        df = pd.read_csv(io.BytesIO(raw), sep=delimiter, on_bad_lines="warn")
        logger.info("Loaded CSV file '%s' with %d rows (delimiter='%s')", uploaded_file.name, len(df), delimiter)
        return df
    except Exception as e:
        logger.error("Failed to read CSV file '%s': %s", uploaded_file.name, e)
        raise ValueError(f"Error reading CSV file: {e}")


def load_sample_reviews() -> pd.DataFrame:
    """Load built-in sample reviews."""
    df = pd.read_csv("data/reviews_sample.csv")
    logger.info("Loaded sample reviews: %d rows", len(df))
    return df


def load_sample_surveys() -> pd.DataFrame:
    """Load built-in sample surveys."""
    df = pd.read_csv("data/surveys_sample.csv")
    logger.info("Loaded sample surveys: %d rows", len(df))
    return df


# ── Cleaning ──────────────────────────────────────────────────────────────────


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate reviews DataFrame."""
    df = df.copy()

    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]

    expected = {"review_text", "rating", "source", "language"}
    missing = expected - set(df.columns)
    if missing:
        logger.warning("Reviews missing columns: %s", missing)
        for col in missing:
            df[col] = None

    # Remove exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    dupes = before - len(df)
    if dupes:
        logger.info("Removed %d duplicate review rows", dupes)

    # Rating validation: must be int 1-5, else NULL
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    invalid_mask = ~df["rating"].between(1, 5) & df["rating"].notna()
    n_invalid = invalid_mask.sum()
    if n_invalid:
        logger.warning("Set %d out-of-range ratings to NULL", n_invalid)
        df.loc[invalid_mask, "rating"] = None

    # Coerce to nullable int
    df["rating"] = df["rating"].astype("Int64")

    # Strip strings
    for col in ["review_text", "source", "language"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({"nan": None, "None": None, "": None})

    return df.reset_index(drop=True)


def clean_surveys(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate surveys DataFrame."""
    df = df.copy()

    df.columns = [c.strip().lower() for c in df.columns]

    expected = {"nps_score", "csat_score", "ces_score", "arrival_score"}
    missing = expected - set(df.columns)
    if missing:
        logger.warning("Surveys missing columns: %s", missing)
        for col in missing:
            df[col] = None

    before = len(df)
    df = df.drop_duplicates()
    dupes = before - len(df)
    if dupes:
        logger.info("Removed %d duplicate survey rows", dupes)

    # Validate score ranges
    ranges = {
        "nps_score": (0, 10),
        "csat_score": (1, 5),
        "ces_score": (1, 5),
        "arrival_score": (1, 5),
    }

    for col, (lo, hi) in ranges.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            invalid_mask = ~df[col].between(lo, hi) & df[col].notna()
            n_invalid = invalid_mask.sum()
            if n_invalid:
                logger.warning("Set %d out-of-range values in '%s' to NULL", n_invalid, col)
                df.loc[invalid_mask, col] = None

    return df.reset_index(drop=True)
