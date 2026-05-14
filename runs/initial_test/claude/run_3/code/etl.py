"""ETL module: loading, validation, and transformation of hotel review/survey data."""

import logging
import io
import pandas as pd

logger = logging.getLogger("hotel_reputation")


def detect_delimiter(content_bytes: bytes) -> str:
    """Detect CSV delimiter (comma or semicolon) from first lines."""
    try:
        head = content_bytes[:2048].decode("utf-8", errors="replace")
        first_lines = head.split("\n")[:5]
        semicolons = sum(line.count(";") for line in first_lines)
        commas = sum(line.count(",") for line in first_lines)
        delimiter = ";" if semicolons > commas else ","
        logger.info("Detected delimiter: '%s' (commas=%d, semicolons=%d)", delimiter, commas, semicolons)
        return delimiter
    except Exception:
        logger.warning("Could not detect delimiter, defaulting to comma")
        return ","


def load_file(uploaded_file=None, file_path: str = None) -> pd.DataFrame:
    """Load a CSV or Excel file into a DataFrame with robust error handling."""
    try:
        if uploaded_file is not None:
            name = uploaded_file.name.lower()
            content = uploaded_file.getvalue()
            if name.endswith((".xlsx", ".xls")):
                logger.info("Reading Excel file: %s", uploaded_file.name)
                return pd.read_excel(io.BytesIO(content), engine="openpyxl")
            else:
                delimiter = detect_delimiter(content)
                return pd.read_csv(io.BytesIO(content), sep=delimiter, on_bad_lines="warn")
        elif file_path is not None:
            if file_path.endswith((".xlsx", ".xls")):
                logger.info("Reading Excel file: %s", file_path)
                return pd.read_excel(file_path, engine="openpyxl")
            else:
                with open(file_path, "rb") as f:
                    content = f.read()
                delimiter = detect_delimiter(content)
                return pd.read_csv(io.BytesIO(content), sep=delimiter, on_bad_lines="warn")
    except Exception as e:
        logger.error("Failed to load file: %s", e)
        return None
    return None


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase and strip column names."""
    df.columns = [col.strip().lower() for col in df.columns]
    return df


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate reviews DataFrame."""
    df = normalize_columns(df.copy())
    df = df.drop_duplicates()

    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
        invalid_mask = ~df["rating"].between(1, 5) & df["rating"].notna()
        n_invalid = invalid_mask.sum()
        if n_invalid > 0:
            logger.warning("Reviews: %d rating values out of range [1-5] set to NULL", n_invalid)
            df.loc[invalid_mask, "rating"] = None
    else:
        logger.warning("Reviews: column 'rating' not found")

    if "review_text" in df.columns:
        df["review_text"] = df["review_text"].astype(str).str.strip()
    else:
        logger.warning("Reviews: column 'review_text' not found")

    if "source" in df.columns:
        df["source"] = df["source"].astype(str).str.strip()

    if "language" in df.columns:
        df["language"] = df["language"].astype(str).str.strip()

    logger.info("Reviews cleaned: %d rows", len(df))
    return df


def clean_surveys(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate surveys DataFrame."""
    df = normalize_columns(df.copy())
    df = df.drop_duplicates()

    score_ranges = {
        "nps_score": (0, 10),
        "csat_score": (1, 5),
        "ces_score": (1, 5),
        "arrival_score": (1, 5),
    }

    for col, (lo, hi) in score_ranges.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            invalid_mask = ~df[col].between(lo, hi) & df[col].notna()
            n_invalid = invalid_mask.sum()
            if n_invalid > 0:
                logger.warning("Surveys: %d values in '%s' out of range [%d-%d] set to NULL", n_invalid, col, lo, hi)
                df.loc[invalid_mask, col] = None
        else:
            logger.warning("Surveys: column '%s' not found", col)

    logger.info("Surveys cleaned: %d rows", len(df))
    return df
