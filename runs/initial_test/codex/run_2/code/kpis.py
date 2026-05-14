"""KPI calculations for hotel reputation dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _as_nullable_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _round_or_none(value: float | None) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), 2)


def calculate_nps(surveys_df: pd.DataFrame) -> float | None:
    valid = _as_nullable_numeric(surveys_df.get("nps_score", pd.Series(dtype="float64"))).dropna()
    if valid.empty:
        return None

    total = len(valid)
    promoters_pct = (valid.ge(9).sum() / total) * 100
    detractors_pct = (valid.le(6).sum() / total) * 100
    return _round_or_none(promoters_pct - detractors_pct)


def calculate_csat(surveys_df: pd.DataFrame) -> float | None:
    valid = _as_nullable_numeric(surveys_df.get("csat_score", pd.Series(dtype="float64"))).dropna()
    if valid.empty:
        return None
    return _round_or_none((valid.ge(4).sum() / len(valid)) * 100)


def calculate_ces(surveys_df: pd.DataFrame) -> float | None:
    valid = _as_nullable_numeric(surveys_df.get("ces_score", pd.Series(dtype="float64"))).dropna()
    if valid.empty:
        return None
    return _round_or_none(valid.mean())


def calculate_arrival(surveys_df: pd.DataFrame) -> float | None:
    valid = _as_nullable_numeric(surveys_df.get("arrival_score", pd.Series(dtype="float64"))).dropna()
    if valid.empty:
        return None
    return _round_or_none((valid.ge(4).sum() / len(valid)) * 100)


def compute_kpis(processed_reviews: pd.DataFrame, surveys_df: pd.DataFrame) -> dict[str, Any]:
    total_reviews = int(len(processed_reviews))
    sentiment_counts = (
        processed_reviews["sentiment"]
        .value_counts(dropna=False)
        .reindex(["positive", "neutral", "negative"], fill_value=0)
    )
    negative_pct = (
        _round_or_none((sentiment_counts["negative"] / total_reviews) * 100)
        if total_reviews > 0
        else None
    )

    topic_counts = processed_reviews["topic"].value_counts() if "topic" in processed_reviews else pd.Series()
    dominant_topic = topic_counts.index[0] if not topic_counts.empty else None

    inconsistency_count = (
        int(processed_reviews["is_inconsistent"].fillna(False).sum())
        if "is_inconsistent" in processed_reviews
        else 0
    )
    inconsistency_pct = (
        _round_or_none((inconsistency_count / total_reviews) * 100) if total_reviews > 0 else None
    )

    return {
        "nps": calculate_nps(surveys_df),
        "csat": calculate_csat(surveys_df),
        "ces": calculate_ces(surveys_df),
        "arrival": calculate_arrival(surveys_df),
        "total_reviews": total_reviews,
        "negative_pct": negative_pct,
        "dominant_topic": dominant_topic,
        "inconsistency_count": inconsistency_count,
        "inconsistency_pct": inconsistency_pct,
        "sentiment_counts": sentiment_counts.to_dict(),
    }


def generate_insights(processed_reviews: pd.DataFrame, kpis: dict[str, Any]) -> list[str]:
    insights: list[str] = []

    negative_pct = kpis.get("negative_pct")
    if negative_pct is None:
        insights.append("No hay datos suficientes para calcular el porcentaje de reseñas negativas.")
    else:
        insights.append(f"El {negative_pct:.2f}% de las reseñas fue clasificado como negativo.")

    dominant_topic = kpis.get("dominant_topic")
    if dominant_topic:
        insights.append(f"El tópico dominante detectado es '{dominant_topic}'.")
    else:
        insights.append("No hay datos suficientes para identificar un tópico dominante.")

    inconsistency_count = kpis.get("inconsistency_count", 0)
    inconsistency_pct = kpis.get("inconsistency_pct")
    if kpis.get("total_reviews", 0) == 0:
        insights.append("No hay reseñas para evaluar inconsistencias entre rating y sentimiento.")
    else:
        insights.append(
            "Se detectaron "
            f"{inconsistency_count} inconsistencias "
            f"({inconsistency_pct:.2f}% del total de reseñas)."
        )

    nps_value = kpis.get("nps")
    if nps_value is None:
        insights.append("No hay datos válidos de NPS para calcular esta métrica.")
    else:
        insights.append(f"El NPS calculado es {nps_value:.2f}.")

    return insights
