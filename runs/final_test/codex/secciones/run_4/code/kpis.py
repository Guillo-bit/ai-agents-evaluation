from __future__ import annotations

import pandas as pd


def _safe_pct(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float((numerator / denominator) * 100.0)


def _compute_nps(series: pd.Series) -> float:
    valid = series.dropna()
    total = len(valid)
    if total == 0:
        return 0.0
    promoters = (valid >= 9).sum()
    detractors = (valid <= 6).sum()
    return _safe_pct(promoters, total) - _safe_pct(detractors, total)


def _web_to_nps_scale(rating_series: pd.Series) -> pd.Series:
    """
    Mapea rating 1-5 a escala aproximada 0-10 para comparación.
    """
    valid = rating_series.astype(float)
    return (valid - 1.0) * 2.5


def compute_source_kpis(df: pd.DataFrame, source_type: str) -> dict[str, float]:
    source_df = df[df["source_type"] == source_type].copy()
    if source_df.empty:
        return {
            "sat_llegada": 0.0,
            "nps": 0.0,
            "csat": 0.0,
            "ces": 0.0,
            "tasa_inconsistencias": 0.0,
            "volumen": 0.0,
        }

    if source_type == "SURVEY":
        llegada = pd.to_numeric(source_df["llegada"], errors="coerce")
        nps = pd.to_numeric(source_df["nps"], errors="coerce")
        csat = pd.to_numeric(source_df["csat"], errors="coerce")
        ces = pd.to_numeric(source_df["ces"], errors="coerce")
        rating_ref = csat.copy()
    else:
        rating = pd.to_numeric(source_df["rating"], errors="coerce")
        llegada = rating
        nps = _web_to_nps_scale(rating.dropna())
        csat = rating
        ces = rating
        rating_ref = rating

    sat_llegada = _safe_pct((llegada >= 4).sum(), llegada.notna().sum())
    nps_score = _compute_nps(nps)
    csat_score = _safe_pct((csat >= 4).sum(), csat.notna().sum())
    ces_avg = float(ces.dropna().mean()) if ces.notna().any() else 0.0

    inconsistencies = pd.to_numeric(
        source_df["inconsistency_flag"], errors="coerce"
    ).fillna(0)
    total_records = rating_ref.notna().sum() if source_type == "WEB" else len(source_df)
    inconsistency_rate = _safe_pct(float(inconsistencies.sum()), float(total_records))

    return {
        "sat_llegada": round(sat_llegada, 2),
        "nps": round(nps_score, 2),
        "csat": round(csat_score, 2),
        "ces": round(ces_avg, 2),
        "tasa_inconsistencias": round(inconsistency_rate, 2),
        "volumen": float(len(source_df)),
    }


def compute_kpi_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    working = df.copy()
    if "status" in working.columns:
        working = working[working["status"].fillna("SUCCESS") != "FAILED"]

    web_kpis = compute_source_kpis(working, "WEB")
    survey_kpis = compute_source_kpis(working, "SURVEY")

    summary = pd.DataFrame(
        [
            {
                "KPI": "Sat. Llegada (%)",
                "WEB": web_kpis["sat_llegada"],
                "SURVEY": survey_kpis["sat_llegada"],
            },
            {
                "KPI": "NPS",
                "WEB": web_kpis["nps"],
                "SURVEY": survey_kpis["nps"],
            },
            {
                "KPI": "CSAT (%)",
                "WEB": web_kpis["csat"],
                "SURVEY": survey_kpis["csat"],
            },
            {
                "KPI": "CES (1-5)",
                "WEB": web_kpis["ces"],
                "SURVEY": survey_kpis["ces"],
            },
            {
                "KPI": "Tasa inconsistencias (%)",
                "WEB": web_kpis["tasa_inconsistencias"],
                "SURVEY": survey_kpis["tasa_inconsistencias"],
            },
            {
                "KPI": "Volumen",
                "WEB": int(web_kpis["volumen"]),
                "SURVEY": int(survey_kpis["volumen"]),
            },
        ]
    )

    return summary, {"WEB": web_kpis, "SURVEY": survey_kpis}


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    working = df[df["status"] == "SUCCESS"].copy()
    if working.empty:
        return pd.DataFrame(columns=["source_type", "sentiment", "total"])
    working = working.dropna(subset=["sentiment"])
    if working.empty:
        return pd.DataFrame(columns=["source_type", "sentiment", "total"])

    grouped = (
        working.groupby(["source_type", "sentiment"], dropna=False)
        .size()
        .reset_index(name="total")
        .sort_values(["source_type", "total"], ascending=[True, False])
    )
    return grouped


def topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    working = df[df["status"] == "SUCCESS"].copy()
    if working.empty:
        return pd.DataFrame(columns=["source_type", "topic", "total"])
    working = working.dropna(subset=["topic"])
    if working.empty:
        return pd.DataFrame(columns=["source_type", "topic", "total"])

    grouped = (
        working.groupby(["source_type", "topic"], dropna=False)
        .size()
        .reset_index(name="total")
        .sort_values(["source_type", "total"], ascending=[True, False])
    )
    return grouped


def temporal_volume(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    working["date"] = pd.to_datetime(working["date"], errors="coerce")
    working = working.dropna(subset=["date"])
    if working.empty:
        return pd.DataFrame(columns=["date", "source_type", "total"])

    grouped = (
        working.groupby([working["date"].dt.date, "source_type"])
        .size()
        .reset_index(name="total")
    )
    grouped.columns = ["date", "source_type", "total"]
    grouped["date"] = pd.to_datetime(grouped["date"])
    output = grouped.sort_values(["date", "source_type"]).reset_index(drop=True)
    return output


def build_gap_analysis(df: pd.DataFrame) -> dict[str, float | str]:
    working = df[df["status"] == "SUCCESS"].copy()
    if working.empty:
        return {
            "gap_sentimiento_negativo": 0.0,
            "gap_inconsistencias": 0.0,
            "topico_web": "N/D",
            "topico_survey": "N/D",
        }

    sentiment_share = (
        working.pivot_table(
            index="source_type",
            columns="sentiment",
            values="id",
            aggfunc="count",
            fill_value=0,
        )
        .astype(float)
    )
    sentiment_pct = sentiment_share.div(sentiment_share.sum(axis=1), axis=0) * 100.0

    web_neg = float(sentiment_pct.loc["WEB", "Negativo"]) if "WEB" in sentiment_pct.index and "Negativo" in sentiment_pct.columns else 0.0
    survey_neg = (
        float(sentiment_pct.loc["SURVEY", "Negativo"])
        if "SURVEY" in sentiment_pct.index and "Negativo" in sentiment_pct.columns
        else 0.0
    )

    inconsistencies = (
        working.groupby("source_type")["inconsistency_flag"]
        .mean()
        .fillna(0.0)
        .mul(100.0)
    )
    web_inc = float(inconsistencies.get("WEB", 0.0))
    survey_inc = float(inconsistencies.get("SURVEY", 0.0))

    topic_web = (
        working[working["source_type"] == "WEB"]["topic"]
        .dropna()
        .value_counts()
        .head(1)
    )
    topic_survey = (
        working[working["source_type"] == "SURVEY"]["topic"]
        .dropna()
        .value_counts()
        .head(1)
    )

    return {
        "gap_sentimiento_negativo": round(survey_neg - web_neg, 2),
        "gap_inconsistencias": round(survey_inc - web_inc, 2),
        "topico_web": str(topic_web.index[0]) if not topic_web.empty else "N/D",
        "topico_survey": str(topic_survey.index[0]) if not topic_survey.empty else "N/D",
    }


def build_automatic_insights(df: pd.DataFrame) -> list[str]:
    _, raw = compute_kpi_summary(df)
    gap = build_gap_analysis(df)

    insights = [
        (
            f"En encuestas internas, la Sat. de Llegada es {raw['SURVEY']['sat_llegada']:.1f}% "
            f"y en reseñas web es {raw['WEB']['sat_llegada']:.1f}%."
        ),
        (
            f"El NPS interno actual es {raw['SURVEY']['nps']:.1f}, frente a {raw['WEB']['nps']:.1f} "
            "equivalente en reputación web estimada."
        ),
        (
            f"La brecha de sentimiento negativo (SURVEY - WEB) es {gap['gap_sentimiento_negativo']:.1f} puntos."
        ),
        (
            f"El tópico dominante en WEB es {gap['topico_web']}, mientras que en SURVEY domina {gap['topico_survey']}."
        ),
        (
            f"La tasa de inconsistencias es {raw['WEB']['tasa_inconsistencias']:.1f}% en WEB y "
            f"{raw['SURVEY']['tasa_inconsistencias']:.1f}% en SURVEY."
        ),
    ]

    return insights


def strategic_recommendations(df: pd.DataFrame) -> list[str]:
    _, raw = compute_kpi_summary(df)
    gap = build_gap_analysis(df)

    recommendations = [
        (
            "Fortalecer protocolos de llegada y salida con checklists operativos "
            "si la Sat. de Llegada interna está por debajo de 80%."
        ),
        (
            "Implementar un plan mensual de calidad de servicio para el tópico "
            f"'{gap['topico_survey']}' detectado en encuestas."
        ),
        (
            "Alinear promesa comercial y experiencia real para reducir inconsistencias "
            f"(actualmente WEB {raw['WEB']['tasa_inconsistencias']:.1f}% / SURVEY {raw['SURVEY']['tasa_inconsistencias']:.1f}%)."
        ),
        (
            "Diseñar una estrategia de respuesta pública en portales web orientada a "
            f"mitigar comentarios sobre '{gap['topico_web']}' y mejorar reputación externa."
        ),
    ]
    return recommendations
