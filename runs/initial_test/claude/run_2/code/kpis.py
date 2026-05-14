"""KPI calculation module aligned with thesis methodology."""
from __future__ import annotations

import pandas as pd


def calc_nps(series: pd.Series) -> float | None:
    """NPS = %promoters(9-10) - %detractors(0-6). Scale 0-100 for each %."""
    valid = series.dropna()
    if valid.empty:
        return None
    n = len(valid)
    promoters = (valid >= 9).sum()
    detractors = (valid <= 6).sum()
    nps = round((promoters / n - detractors / n) * 100, 2)
    return nps


def calc_csat(series: pd.Series) -> float | None:
    """CSAT = % of scores >= 4. Scale 0-100."""
    valid = series.dropna()
    if valid.empty:
        return None
    return round((valid >= 4).sum() / len(valid) * 100, 2)


def calc_ces(series: pd.Series) -> float | None:
    """CES = simple average of valid scores."""
    valid = series.dropna()
    if valid.empty:
        return None
    return round(valid.mean(), 2)


def calc_arrival(series: pd.Series) -> float | None:
    """Arrival satisfaction = % of scores >= 4. Scale 0-100."""
    valid = series.dropna()
    if valid.empty:
        return None
    return round((valid >= 4).sum() / len(valid) * 100, 2)


def calculate_all_kpis(surveys: pd.DataFrame) -> dict:
    """Return a dict with all KPIs computed from surveys DataFrame."""
    kpis: dict = {
        "nps": None,
        "csat": None,
        "ces": None,
        "arrival": None,
    }
    if surveys.empty:
        return kpis

    if "nps_score" in surveys.columns:
        kpis["nps"] = calc_nps(surveys["nps_score"])
    if "csat_score" in surveys.columns:
        kpis["csat"] = calc_csat(surveys["csat_score"])
    if "ces_score" in surveys.columns:
        kpis["ces"] = calc_ces(surveys["ces_score"])
    if "arrival_score" in surveys.columns:
        kpis["arrival"] = calc_arrival(surveys["arrival_score"])

    return kpis
