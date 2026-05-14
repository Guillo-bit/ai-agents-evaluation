from __future__ import annotations

import pandas as pd


def _valid_series(series: pd.Series, min_value: float, max_value: float) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.where(numeric.between(min_value, max_value))


def _percentage(condition_count: int, valid_count: int) -> float | None:
    if valid_count == 0:
        return None
    return round((condition_count / valid_count) * 100, 2)


def compute_kpis(surveys_df: pd.DataFrame) -> dict[str, float | int | None]:
    nps_values = _valid_series(surveys_df["nps_score"], 0, 10).dropna()
    csat_values = _valid_series(surveys_df["csat_score"], 1, 5).dropna()
    ces_values = _valid_series(surveys_df["ces_score"], 1, 5).dropna()
    arrival_values = _valid_series(surveys_df["arrival_score"], 1, 5).dropna()

    nps_valid = int(nps_values.shape[0])
    csat_valid = int(csat_values.shape[0])
    ces_valid = int(ces_values.shape[0])
    arrival_valid = int(arrival_values.shape[0])

    if nps_valid > 0:
        promoters = int((nps_values >= 9).sum())
        detractors = int((nps_values <= 6).sum())
        promoters_pct = (promoters / nps_valid) * 100
        detractors_pct = (detractors / nps_valid) * 100
        nps = round(promoters_pct - detractors_pct, 2)
    else:
        nps = None

    csat = _percentage(int((csat_values >= 4).sum()), csat_valid)
    arrival = _percentage(int((arrival_values >= 4).sum()), arrival_valid)
    ces = round(float(ces_values.mean()), 2) if ces_valid > 0 else None

    return {
        "nps": nps,
        "csat": csat,
        "ces": ces,
        "arrival": arrival,
        "nps_valid_count": nps_valid,
        "csat_valid_count": csat_valid,
        "ces_valid_count": ces_valid,
        "arrival_valid_count": arrival_valid,
    }
