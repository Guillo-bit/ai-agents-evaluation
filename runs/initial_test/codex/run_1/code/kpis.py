"""KPI calculations aligned with thesis rules."""

from __future__ import annotations

import pandas as pd


def _to_valid_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").dropna()


def calculate_nps(nps_series: pd.Series) -> float | None:
    valid = _to_valid_numeric(nps_series)
    if valid.empty:
        return None

    promoters_pct = (valid.between(9, 10).sum() / len(valid)) * 100
    detractors_pct = (valid.between(0, 6).sum() / len(valid)) * 100
    return round(float(promoters_pct - detractors_pct), 2)


def calculate_csat(csat_series: pd.Series) -> float | None:
    valid = _to_valid_numeric(csat_series)
    if valid.empty:
        return None
    csat_pct = (valid.ge(4).sum() / len(valid)) * 100
    return round(float(csat_pct), 2)


def calculate_ces(ces_series: pd.Series) -> float | None:
    valid = _to_valid_numeric(ces_series)
    if valid.empty:
        return None
    return round(float(valid.mean()), 2)


def calculate_arrival(arrival_series: pd.Series) -> float | None:
    valid = _to_valid_numeric(arrival_series)
    if valid.empty:
        return None
    arrival_pct = (valid.ge(4).sum() / len(valid)) * 100
    return round(float(arrival_pct), 2)


def calculate_kpis(surveys_df: pd.DataFrame) -> dict[str, float | None]:
    if surveys_df.empty:
        return {"NPS": None, "CSAT": None, "CES": None, "Arrival": None}

    return {
        "NPS": calculate_nps(surveys_df["nps_score"]),
        "CSAT": calculate_csat(surveys_df["csat_score"]),
        "CES": calculate_ces(surveys_df["ces_score"]),
        "Arrival": calculate_arrival(surveys_df["arrival_score"]),
    }
