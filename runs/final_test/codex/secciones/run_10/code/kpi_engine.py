"""Cálculo de KPIs e insights con pandas."""

from __future__ import annotations

import numpy as np
import pandas as pd


SENTIMENT_TO_SCORE = {"Positivo": 1, "Neutral": 0, "Negativo": -1}


def _safe_percent(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float((numerator / denominator) * 100)


def calculate_survey_kpis(survey_df: pd.DataFrame) -> dict[str, float]:
    """Calcula Sat Llegada, NPS, CSAT y CES usando solo pandas."""
    if survey_df.empty:
        return {
            "sat_llegada": 0.0,
            "nps": 0.0,
            "csat": 0.0,
            "ces": 0.0,
            "total_surveys": 0.0,
        }

    work = survey_df.copy()
    total = float(len(work))

    sat_llegada = _safe_percent((work["llegada"] >= 4).sum(), total)
    promoters = _safe_percent(((work["nps"] >= 9) & (work["nps"] <= 10)).sum(), total)
    detractors = _safe_percent((work["nps"] <= 6).sum(), total)
    nps = promoters - detractors
    csat = _safe_percent((work["csat"] >= 4).sum(), total)
    ces = float(work["ces"].mean()) if not work["ces"].dropna().empty else 0.0

    return {
        "sat_llegada": sat_llegada,
        "nps": nps,
        "csat": csat,
        "ces": ces,
        "total_surveys": total,
    }


def calculate_inconsistency_rate(feedback_analysis_df: pd.DataFrame) -> float:
    """Calcula tasa de inconsistencias sobre registros procesados exitosamente."""
    if feedback_analysis_df.empty:
        return 0.0

    success = feedback_analysis_df[feedback_analysis_df["status"] == "SUCCESS"].copy()
    if success.empty:
        return 0.0

    flagged = success["inconsistency_flag"].fillna(0).astype(int).sum()
    total = len(success)
    return _safe_percent(float(flagged), float(total))


def calculate_source_level_metrics(
    feedback_analysis_df: pd.DataFrame,
    survey_df: pd.DataFrame,
) -> pd.DataFrame:
    """Construye tabla comparativa de KPIs WEB vs SURVEY."""
    if feedback_analysis_df.empty:
        return pd.DataFrame(
            {
                "Métrica": ["Total registros", "% Sentimiento positivo", "Tasa inconsistencias", "CSAT", "NPS", "CES", "Sat. Llegada"],
                "WEB": [0, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan],
                "SURVEY": [0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
        )

    success = feedback_analysis_df[feedback_analysis_df["status"] == "SUCCESS"].copy()

    web = success[success["source_type"] == "WEB"].copy()
    survey = success[success["source_type"] == "SURVEY"].copy()

    web_total = float(len(web))
    survey_total = float(len(survey))

    web_positive = _safe_percent((web["sentiment"] == "Positivo").sum(), web_total)
    survey_positive = _safe_percent((survey["sentiment"] == "Positivo").sum(), survey_total)

    web_inconsistency = _safe_percent(web["inconsistency_flag"].fillna(0).astype(int).sum(), web_total)
    survey_inconsistency = _safe_percent(survey["inconsistency_flag"].fillna(0).astype(int).sum(), survey_total)

    web_csat = _safe_percent((web["rating"] >= 4).sum(), web_total)
    survey_kpis = calculate_survey_kpis(survey_df)

    table = pd.DataFrame(
        {
            "Métrica": [
                "Total registros",
                "% Sentimiento positivo",
                "Tasa inconsistencias",
                "CSAT",
                "NPS",
                "CES",
                "Sat. Llegada",
            ],
            "WEB": [
                int(web_total),
                round(web_positive, 2),
                round(web_inconsistency, 2),
                round(web_csat, 2),
                np.nan,
                np.nan,
                np.nan,
            ],
            "SURVEY": [
                int(survey_total),
                round(survey_positive, 2),
                round(survey_inconsistency, 2),
                round(survey_kpis["csat"], 2),
                round(survey_kpis["nps"], 2),
                round(survey_kpis["ces"], 2),
                round(survey_kpis["sat_llegada"], 2),
            ],
        }
    )

    return table


def build_gap_analysis(feedback_analysis_df: pd.DataFrame) -> dict[str, object]:
    """Compara resultados cualitativos entre WEB y SURVEY."""
    success = feedback_analysis_df[feedback_analysis_df["status"] == "SUCCESS"].copy()

    if success.empty:
        return {
            "diagnosis": "Sin datos procesados para calcular brechas cualitativas.",
            "gap_table": pd.DataFrame(columns=["topic", "WEB", "SURVEY", "gap_web_minus_survey"]),
            "recommendations": [
                "Activar procesamiento NLP para habilitar diagnóstico de brechas.",
                "Priorizar una muestra balanceada entre reseñas web y encuestas.",
                "Revisar consistencia entre rating y sentimiento por canal.",
                "Configurar seguimiento semanal de tópicos críticos.",
            ],
        }

    work = success.copy()
    work["sentiment_score"] = work["sentiment"].map(SENTIMENT_TO_SCORE).fillna(0)

    grouped = (
        work.groupby(["topic", "source_type"], as_index=False)["sentiment_score"]
        .mean()
        .pivot(index="topic", columns="source_type", values="sentiment_score")
        .fillna(0)
        .reset_index()
    )

    if "WEB" not in grouped.columns:
        grouped["WEB"] = 0.0
    if "SURVEY" not in grouped.columns:
        grouped["SURVEY"] = 0.0

    grouped["gap_web_minus_survey"] = grouped["WEB"] - grouped["SURVEY"]
    grouped = grouped.sort_values("gap_web_minus_survey", ascending=True)

    worst_topic = grouped.iloc[0]["topic"] if not grouped.empty else "Instalaciones"

    web_negative_rate = _safe_percent(
        (work[(work["source_type"] == "WEB")]["sentiment"] == "Negativo").sum(),
        float((work["source_type"] == "WEB").sum()),
    )
    survey_negative_rate = _safe_percent(
        (work[(work["source_type"] == "SURVEY")]["sentiment"] == "Negativo").sum(),
        float((work["source_type"] == "SURVEY").sum()),
    )

    diagnosis = (
        f"La mayor brecha cualitativa se observa en '{worst_topic}', donde la percepción web "
        f"está por debajo de la percepción interna. Negatividad WEB: {web_negative_rate:.1f}% "
        f"vs SURVEY: {survey_negative_rate:.1f}%."
    )

    recommendations = [
        f"Diseñar plan de choque para el tópico '{worst_topic}' con responsables y SLA semanales.",
        "Estandarizar guiones de atención en puntos de fricción de check-in/out y recepción.",
        "Incorporar auditorías quincenales de limpieza e instalaciones con checklist trazable.",
        "Alinear comunicación comercial con capacidad operativa para reducir promesas incumplidas.",
    ]

    return {
        "diagnosis": diagnosis,
        "gap_table": grouped,
        "recommendations": recommendations,
    }


def generate_automatic_insights(
    feedback_analysis_df: pd.DataFrame,
    survey_df: pd.DataFrame,
) -> list[str]:
    """Redacta conclusiones automáticas basadas en comparativa de fuentes."""
    if feedback_analysis_df.empty:
        return ["No hay datos procesados para generar insights."]

    success = feedback_analysis_df[feedback_analysis_df["status"] == "SUCCESS"].copy()
    if success.empty:
        return ["Existen registros, pero aún no hay análisis NLP exitosos."]

    source_table = calculate_source_level_metrics(success, survey_df)
    web_pos = float(source_table.loc[source_table["Métrica"] == "% Sentimiento positivo", "WEB"].iloc[0])
    survey_pos = float(source_table.loc[source_table["Métrica"] == "% Sentimiento positivo", "SURVEY"].iloc[0])

    top_negative_topics = (
        success[success["sentiment"] == "Negativo"]
        .groupby("topic")
        .size()
        .sort_values(ascending=False)
    )
    top_topic = top_negative_topics.index[0] if not top_negative_topics.empty else "Instalaciones"

    inconsistency_rate = calculate_inconsistency_rate(success)

    insights = [
        f"Las encuestas internas muestran {survey_pos:.1f}% de sentimiento positivo frente a {web_pos:.1f}% en reseñas públicas.",
        f"El tópico con mayor carga negativa es '{top_topic}', por lo que debe priorizarse en el plan operativo.",
        f"La tasa de inconsistencias rating-sentimiento es {inconsistency_rate:.1f}%, útil para detectar ruido en la medición declarativa.",
    ]

    return insights
