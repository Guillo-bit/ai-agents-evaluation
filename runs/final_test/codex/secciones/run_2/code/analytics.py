"""Cálculos KPI y análisis de brechas usando exclusivamente pandas."""

from __future__ import annotations

from typing import Any

import pandas as pd


def load_dataframes(conn) -> dict[str, pd.DataFrame]:
    """Carga tablas principales desde SQLite a DataFrames."""
    unified = pd.read_sql_query("SELECT * FROM unified_feedback", conn)
    analysis = pd.read_sql_query("SELECT * FROM processed_analysis", conn)
    survey = pd.read_sql_query("SELECT * FROM survey_metrics", conn)

    if not unified.empty:
        unified["date"] = pd.to_datetime(unified["date"], errors="coerce")
        unified = unified.sort_values("date", ascending=True)

    merged = unified.merge(
        analysis,
        left_on="id",
        right_on="unified_id",
        how="left",
        suffixes=("", "_analysis"),
    )
    if not survey.empty:
        merged = merged.merge(
            survey,
            left_on="id",
            right_on="unified_id",
            how="left",
            suffixes=("", "_survey"),
        )

    # Garantiza esquema estable para cálculos KPI aunque no haya encuestas cargadas.
    for col in ["nps", "csat", "llegada", "ces", "survey_id"]:
        if col not in merged.columns:
            merged[col] = pd.NA

    return {
        "unified": unified,
        "analysis": analysis,
        "survey": survey,
        "merged": merged,
    }


def _percentage(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0
    return round((numerator / denominator) * 100.0, 2)


def compute_survey_kpis(merged: pd.DataFrame) -> dict[str, Any]:
    """KPIs de encuestas internas (SURVEY)."""
    survey = merged[merged["source_type"] == "SURVEY"].copy()
    total = len(survey)

    nps_base = survey["nps"].dropna()
    promoters = ((nps_base >= 9) & (nps_base <= 10)).sum()
    detractors = ((nps_base >= 0) & (nps_base <= 6)).sum()
    nps_score = _percentage(promoters, len(nps_base)) - _percentage(detractors, len(nps_base))

    csat_base = survey["csat"].dropna()
    llegada_base = survey["llegada"].dropna()
    ces_base = survey["ces"].dropna()

    incons = (survey["inconsistency_flag"] == 1).sum()

    return {
        "volumen": total,
        "nps": round(nps_score, 2),
        "csat": _percentage((csat_base >= 4).sum(), len(csat_base)),
        "sat_llegada": _percentage((llegada_base >= 4).sum(), len(llegada_base)),
        "ces": round(float(ces_base.mean()), 2) if not ces_base.empty else 0.0,
        "inconsistencia": _percentage(incons, total),
    }


def compute_web_kpis(merged: pd.DataFrame) -> dict[str, Any]:
    """KPIs de reputación pública WEB."""
    web = merged[merged["source_type"] == "WEB"].copy()
    total = len(web)

    rating_base = web["rating"].dropna()
    csat_proxy = _percentage((rating_base >= 4).sum(), len(rating_base))
    incons = (web["inconsistency_flag"] == 1).sum()

    return {
        "volumen": total,
        "nps": None,
        "csat": csat_proxy,
        "sat_llegada": None,
        "ces": None,
        "inconsistencia": _percentage(incons, total),
    }


def compute_global_kpis(merged: pd.DataFrame) -> dict[str, Any]:
    """KPIs globales agregados."""
    total = len(merged)
    analyzed = merged[merged["status"] == "SUCCESS"]
    incons = (analyzed["inconsistency_flag"] == 1).sum()

    return {
        "total_registros": total,
        "procesados_ok": len(analyzed),
        "tasa_inconsistencias": _percentage(incons, len(analyzed)),
        "pendientes": int(merged["status"].isna().sum()),
        "fallidos": int((merged["status"] == "FAILED").sum()),
    }


def comparative_kpi_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Tabla comparativa de KPIs WEB vs SURVEY."""
    web = compute_web_kpis(merged)
    survey = compute_survey_kpis(merged)

    rows = [
        {
            "Fuente": "WEB",
            "Volumen": web["volumen"],
            "NPS": "N/A",
            "CSAT (%)": web["csat"],
            "Sat. Llegada (%)": "N/A",
            "CES": "N/A",
            "Inconsistencias (%)": web["inconsistencia"],
        },
        {
            "Fuente": "SURVEY",
            "Volumen": survey["volumen"],
            "NPS": survey["nps"],
            "CSAT (%)": survey["csat"],
            "Sat. Llegada (%)": survey["sat_llegada"],
            "CES": survey["ces"],
            "Inconsistencias (%)": survey["inconsistencia"],
        },
    ]
    return pd.DataFrame(rows)


def sentiment_distribution(merged: pd.DataFrame) -> pd.DataFrame:
    """Distribución de sentimiento por fuente."""
    df = merged.dropna(subset=["sentiment"]).copy()
    if df.empty:
        return pd.DataFrame(columns=["source_type", "sentiment", "total"])

    grouped = (
        df.groupby(["source_type", "sentiment"], as_index=False)
        .size()
        .rename(columns={"size": "total"})
    )
    return grouped


def topic_distribution(merged: pd.DataFrame) -> pd.DataFrame:
    """Distribución de tópicos por fuente."""
    df = merged.dropna(subset=["topic"]).copy()
    if df.empty:
        return pd.DataFrame(columns=["source_type", "topic", "total"])

    grouped = (
        df.groupby(["source_type", "topic"], as_index=False)
        .size()
        .rename(columns={"size": "total"})
    )
    return grouped


def temporal_volume(merged: pd.DataFrame) -> pd.DataFrame:
    """Evolución temporal de volumen por fuente."""
    df = merged.copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "source_type", "total"])

    df = df.dropna(subset=["date"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date

    grouped = (
        df.groupby(["date", "source_type"], as_index=False)
        .size()
        .rename(columns={"size": "total"})
        .sort_values("date", ascending=True)
    )
    return grouped


def gap_analysis(merged: pd.DataFrame) -> dict[str, Any]:
    """Compara diferencias cualitativas entre WEB y SURVEY."""
    df = merged.dropna(subset=["sentiment", "topic"]).copy()
    if df.empty:
        return {
            "brechas": ["Aún no hay datos procesados para evaluar brechas."],
            "recomendaciones": [
                "Completar procesamiento NLP de ambas fuentes para habilitar diagnóstico comparativo."
            ],
        }

    web = df[df["source_type"] == "WEB"]
    survey = df[df["source_type"] == "SURVEY"]

    web_neg = _percentage((web["sentiment"] == "Negativo").sum(), len(web)) if len(web) else 0.0
    survey_neg = (
        _percentage((survey["sentiment"] == "Negativo").sum(), len(survey)) if len(survey) else 0.0
    )

    web_top_topic = (
        web["topic"].value_counts().idxmax() if not web.empty else "Sin datos"
    )
    survey_top_topic = (
        survey["topic"].value_counts().idxmax() if not survey.empty else "Sin datos"
    )

    web_incons = _percentage((web["inconsistency_flag"] == 1).sum(), len(web)) if len(web) else 0.0
    survey_incons = (
        _percentage((survey["inconsistency_flag"] == 1).sum(), len(survey)) if len(survey) else 0.0
    )

    brechas = [
        (
            f"Brecha de negatividad: WEB={web_neg}% vs SURVEY={survey_neg}%. "
            "Una diferencia alta sugiere desalineación entre percepción pública e interna."
        ),
        (
            f"Tópico dominante WEB: {web_top_topic}; tópico dominante SURVEY: {survey_top_topic}. "
            "La divergencia indica focos operativos distintos por canal."
        ),
        (
            f"Inconsistencias detectadas: WEB={web_incons}% vs SURVEY={survey_incons}%. "
            "Niveles altos pueden implicar sesgo de respuesta o fricción puntual en experiencia."
        ),
    ]

    recomendaciones = [
        "Alinear protocolos de servicio en los puntos con mayor negatividad y medir mejora semanal.",
        "Diseñar plan de entrenamiento focalizado en el tópico dominante de cada fuente.",
        "Implementar revisión de casos inconsistentes (rating alto con texto negativo y viceversa).",
        "Conectar resultados de encuesta post-estancia con acciones de reputación digital y seguimiento.",
    ]

    return {
        "brechas": brechas,
        "recomendaciones": recomendaciones,
        "resumen": {
            "web_neg": web_neg,
            "survey_neg": survey_neg,
            "web_top_topic": web_top_topic,
            "survey_top_topic": survey_top_topic,
        },
    }


def generate_insights(merged: pd.DataFrame) -> list[str]:
    """Conclusiones automáticas basadas en comparación entre fuentes."""
    table = comparative_kpi_table(merged)
    gap = gap_analysis(merged)

    survey_row = table[table["Fuente"] == "SURVEY"].iloc[0]
    web_row = table[table["Fuente"] == "WEB"].iloc[0]

    insights = [
        (
            f"La fuente SURVEY reporta CSAT {survey_row['CSAT (%)']}% "
            f"frente a {web_row['CSAT (%)']}% en WEB (proxy por rating >= 4)."
        ),
        (
            "El diagnóstico de brechas muestra: "
            f"{gap['brechas'][0]}"
        ),
    ]

    if survey_row["NPS"] != "N/A":
        insights.append(f"NPS actual de encuestas: {survey_row['NPS']} puntos.")

    insights.append("Priorizar mejoras en los tópicos con mayor negatividad para reducir la brecha entre canales.")
    return insights
