"""KPI calculation module aligned with thesis methodology."""
from __future__ import annotations

import pandas as pd


def calculate_nps(series: pd.Series) -> float | None:
    """NPS = % promoters (9-10) - % detractors (0-6). Scale 0-100 for percentages."""
    valid = series.dropna()
    if len(valid) == 0:
        return None
    promoters = (valid >= 9).sum()
    detractors = (valid <= 6).sum()
    nps = round((promoters / len(valid) * 100) - (detractors / len(valid) * 100), 2)
    return nps


def calculate_csat(series: pd.Series) -> float | None:
    """CSAT = % of scores >= 4. Scale 0-100."""
    valid = series.dropna()
    if len(valid) == 0:
        return None
    satisfied = (valid >= 4).sum()
    return round(satisfied / len(valid) * 100, 2)


def calculate_ces(series: pd.Series) -> float | None:
    """CES = average score."""
    valid = series.dropna()
    if len(valid) == 0:
        return None
    return round(valid.mean(), 2)


def calculate_arrival(series: pd.Series) -> float | None:
    """Arrival = % of scores >= 4. Scale 0-100."""
    valid = series.dropna()
    if len(valid) == 0:
        return None
    good = (valid >= 4).sum()
    return round(good / len(valid) * 100, 2)


def compute_all_kpis(surveys_df: pd.DataFrame) -> dict:
    """Compute all KPIs from survey data."""
    kpis = {"nps": None, "csat": None, "ces": None, "arrival": None}
    if surveys_df is None or len(surveys_df) == 0:
        return kpis
    if "nps_score" in surveys_df.columns:
        kpis["nps"] = calculate_nps(surveys_df["nps_score"])
    if "csat_score" in surveys_df.columns:
        kpis["csat"] = calculate_csat(surveys_df["csat_score"])
    if "ces_score" in surveys_df.columns:
        kpis["ces"] = calculate_ces(surveys_df["ces_score"])
    if "arrival_score" in surveys_df.columns:
        kpis["arrival"] = calculate_arrival(surveys_df["arrival_score"])
    return kpis
