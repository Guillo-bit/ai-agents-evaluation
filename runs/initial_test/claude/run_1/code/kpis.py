"""KPI calculations aligned with thesis methodology."""

from typing import Optional
import pandas as pd


def calc_nps(series: pd.Series) -> Optional[float]:
    """NPS = %promoters(9-10) - %detractors(0-6). Scale 0-100 for each %."""
    valid = series.dropna()
    if len(valid) == 0:
        return None
    promoters = (valid >= 9).sum()
    detractors = (valid <= 6).sum()
    nps = round((promoters / len(valid) - detractors / len(valid)) * 100, 2)
    return nps


def calc_csat(series: pd.Series) -> Optional[float]:
    """CSAT = % of scores >= 4. Scale 0-100."""
    valid = series.dropna()
    if len(valid) == 0:
        return None
    return round((valid >= 4).sum() / len(valid) * 100, 2)


def calc_ces(series: pd.Series) -> Optional[float]:
    """CES = average score."""
    valid = series.dropna()
    if len(valid) == 0:
        return None
    return round(valid.mean(), 2)


def calc_arrival(series: pd.Series) -> Optional[float]:
    """Arrival = % of scores >= 4. Scale 0-100."""
    valid = series.dropna()
    if len(valid) == 0:
        return None
    return round((valid >= 4).sum() / len(valid) * 100, 2)


def compute_all_kpis(surveys_df: pd.DataFrame) -> dict:
    """Compute all KPIs from a cleaned surveys DataFrame."""
    return {
        "NPS": calc_nps(surveys_df.get("nps_score", pd.Series(dtype="float64"))),
        "CSAT (%)": calc_csat(surveys_df.get("csat_score", pd.Series(dtype="float64"))),
        "CES (avg)": calc_ces(surveys_df.get("ces_score", pd.Series(dtype="float64"))),
        "Arrival (%)": calc_arrival(surveys_df.get("arrival_score", pd.Series(dtype="float64"))),
    }
