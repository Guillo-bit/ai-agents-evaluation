from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_pct(num: float, den: float) -> float:
    if den <= 0:
        return 0.0
    return float((num / den) * 100)


def compute_survey_kpis(survey_df: pd.DataFrame) -> dict[str, float]:
    if survey_df.empty:
        return {
            "sat_llegada": 0.0,
            "nps": 0.0,
            "csat": 0.0,
            "ces": 0.0,
            "total_encuestas": 0.0,
        }

    frame = survey_df.copy()
    frame["NPS"] = pd.to_numeric(frame.get("NPS"), errors="coerce")
    frame["CSAT"] = pd.to_numeric(frame.get("CSAT"), errors="coerce")
    frame["Llegada"] = pd.to_numeric(frame.get("Llegada"), errors="coerce")
    frame = frame.dropna(subset=["NPS", "CSAT", "Llegada"])

    total = len(frame)
    if total == 0:
        return {
            "sat_llegada": 0.0,
            "nps": 0.0,
            "csat": 0.0,
            "ces": 0.0,
            "total_encuestas": 0.0,
        }

    sat_llegada = _safe_pct((frame["Llegada"] >= 4).sum(), total)
    promoters = _safe_pct(((frame["NPS"] >= 9) & (frame["NPS"] <= 10)).sum(), total)
    detractors = _safe_pct((frame["NPS"] <= 6).sum(), total)
    nps = promoters - detractors
    csat = _safe_pct((frame["CSAT"] >= 4).sum(), total)
    ces = float(frame["Llegada"].mean())

    return {
        "sat_llegada": round(sat_llegada, 2),
        "nps": round(nps, 2),
        "csat": round(csat, 2),
        "ces": round(ces, 2),
        "total_encuestas": float(total),
    }


def compute_inconsistency_rate(analysis_df: pd.DataFrame, source_type: str | None = None) -> float:
    if analysis_df.empty:
        return 0.0

    frame = analysis_df.copy()
    frame = frame[frame["status"] == "SUCCESS"]
    if source_type:
        frame = frame[frame["source_type"] == source_type]

    total = len(frame)
    if total == 0:
        return 0.0

    frame["inconsistency_flag"] = pd.to_numeric(frame["inconsistency_flag"], errors="coerce").fillna(0)
    inconsistencies = (frame["inconsistency_flag"] == 1).sum()
    return round(_safe_pct(inconsistencies, total), 2)


def compute_rating_average(analysis_df: pd.DataFrame, source_type: str | None = None) -> float:
    if analysis_df.empty:
        return 0.0

    frame = analysis_df.copy()
    frame["rating"] = pd.to_numeric(frame.get("rating"), errors="coerce")
    frame = frame.dropna(subset=["rating"])
    if source_type:
        frame = frame[frame["source_type"] == source_type]

    if frame.empty:
        return 0.0
    return round(float(frame["rating"].mean()), 2)


def compute_sentiment_distribution(analysis_df: pd.DataFrame) -> pd.DataFrame:
    if analysis_df.empty:
        return pd.DataFrame(columns=["source_type", "sentiment", "conteo"])

    frame = analysis_df.copy()
    frame = frame[frame["status"] == "SUCCESS"]
    frame = frame.dropna(subset=["sentiment"])

    out = (
        frame.groupby(["source_type", "sentiment"], as_index=False)
        .size()
        .rename(columns={"size": "conteo"})
        .sort_values(["source_type", "sentiment"])
    )
    return out


def compute_topic_distribution(analysis_df: pd.DataFrame) -> pd.DataFrame:
    if analysis_df.empty:
        return pd.DataFrame(columns=["source_type", "topic", "conteo"])

    frame = analysis_df.copy()
    frame = frame[frame["status"] == "SUCCESS"]
    frame = frame.dropna(subset=["topic"])

    out = (
        frame.groupby(["source_type", "topic"], as_index=False)
        .size()
        .rename(columns={"size": "conteo"})
        .sort_values(["source_type", "topic"])
    )
    return out


def compute_temporal_volume(analysis_df: pd.DataFrame) -> pd.DataFrame:
    if analysis_df.empty:
        return pd.DataFrame(columns=["date", "source_type", "volumen"])

    frame = analysis_df.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"])

    out = (
        frame.groupby([frame["date"].dt.date, "source_type"], as_index=False)
        .size()
        .rename(columns={"date": "fecha", "size": "volumen"})
    )
    out["fecha"] = pd.to_datetime(out["fecha"])
    return out.sort_values(["fecha", "source_type"])


def comparative_kpi_table(
    analysis_df: pd.DataFrame,
    survey_df: pd.DataFrame,
) -> pd.DataFrame:
    survey_kpis = compute_survey_kpis(survey_df)
    inconsistency_web = compute_inconsistency_rate(analysis_df, source_type="WEB")
    inconsistency_survey = compute_inconsistency_rate(analysis_df, source_type="SURVEY")

    web_avg_rating = compute_rating_average(analysis_df, source_type="WEB")
    survey_avg_rating = compute_rating_average(analysis_df, source_type="SURVEY")

    rows = [
        {"KPI": "Rating promedio", "Web": web_avg_rating, "Encuestas": survey_avg_rating},
        {"KPI": "Sat. Llegada (%)", "Web": np.nan, "Encuestas": survey_kpis["sat_llegada"]},
        {"KPI": "NPS", "Web": np.nan, "Encuestas": survey_kpis["nps"]},
        {"KPI": "CSAT (%)", "Web": np.nan, "Encuestas": survey_kpis["csat"]},
        {"KPI": "CES (1-5)", "Web": np.nan, "Encuestas": survey_kpis["ces"]},
        {
            "KPI": "Tasa inconsistencias (%)",
            "Web": inconsistency_web,
            "Encuestas": inconsistency_survey,
        },
    ]
    return pd.DataFrame(rows)


def build_gap_analysis(analysis_df: pd.DataFrame) -> dict[str, float | str]:
    if analysis_df.empty:
        return {
            "neg_web": 0.0,
            "neg_survey": 0.0,
            "gap_negativo": 0.0,
            "topico_web": "Sin datos",
            "topico_survey": "Sin datos",
        }

    frame = analysis_df.copy()
    frame = frame[frame["status"] == "SUCCESS"]

    def negative_rate(source: str) -> float:
        part = frame[frame["source_type"] == source]
        if part.empty:
            return 0.0
        return round(_safe_pct((part["sentiment"] == "Negativo").sum(), len(part)), 2)

    def top_topic(source: str) -> str:
        part = frame[(frame["source_type"] == source) & (frame["topic"].notna())]
        if part.empty:
            return "Sin datos"
        return str(part["topic"].value_counts().index[0])

    neg_web = negative_rate("WEB")
    neg_survey = negative_rate("SURVEY")

    return {
        "neg_web": neg_web,
        "neg_survey": neg_survey,
        "gap_negativo": round(neg_web - neg_survey, 2),
        "topico_web": top_topic("WEB"),
        "topico_survey": top_topic("SURVEY"),
    }


def generate_automatic_insights(analysis_df: pd.DataFrame, survey_df: pd.DataFrame) -> list[str]:
    insights: list[str] = []
    gap = build_gap_analysis(analysis_df)
    survey_kpis = compute_survey_kpis(survey_df)

    if gap["gap_negativo"] > 8:
        insights.append(
            "Las reseñas web presentan una negatividad significativamente mayor que las encuestas internas, "
            "lo que sugiere una brecha entre percepción pública y evaluación privada."
        )
    elif gap["gap_negativo"] < -8:
        insights.append(
            "Las encuestas internas concentran más negatividad que las reseñas web, indicando fricción operativa "
            "que aún no impacta con fuerza en reputación pública."
        )
    else:
        insights.append("La brecha de negatividad entre WEB y SURVEY es acotada y no muestra divergencias severas.")

    insights.append(
        f"El tópico dominante en WEB es '{gap['topico_web']}', mientras que en SURVEY domina '{gap['topico_survey']}'."
    )

    if survey_kpis["nps"] < 0:
        insights.append("El NPS es negativo; se recomienda priorizar acciones de recuperación de detractores.")
    elif survey_kpis["nps"] < 30:
        insights.append("El NPS está en zona intermedia; existe margen claro para elevar promotores.")
    else:
        insights.append("El NPS es sólido, pero conviene sostenerlo con mejoras en los tópicos críticos detectados.")

    if survey_kpis["sat_llegada"] < 70:
        insights.append("La satisfacción de llegada está por debajo de 70%, conviene optimizar procesos de recepción y tiempos.")
    else:
        insights.append("La experiencia de llegada se mantiene en buen nivel, con oportunidad de estandarización.")

    return insights
