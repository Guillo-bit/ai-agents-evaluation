"""Cálculo de KPIs y datasets para visualización usando pandas."""

from __future__ import annotations

import sqlite3

import pandas as pd


def fetch_analysis_df(conn: sqlite3.Connection) -> pd.DataFrame:
    """Carga dataset unificado con análisis NLP y métricas de encuesta."""
    query = """
        SELECT
            uf.id,
            uf.text,
            uf.rating,
            uf.date,
            uf.source_name,
            uf.source_type,
            pa.sentiment,
            pa.topic,
            pa.confidence,
            pa.inconsistency_flag,
            pa.status,
            sd.survey_id,
            sd.nps,
            sd.csat,
            sd.arrival,
            sd.ces
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        LEFT JOIN survey_details sd ON sd.unified_id = uf.id
        ORDER BY uf.date ASC, uf.id ASC
    """
    df = pd.read_sql_query(query, conn)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def _safe_percentage(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float((numerator / denominator) * 100)


def calculate_core_kpis(df: pd.DataFrame) -> dict[str, float]:
    """KPIs globales con base en registros procesados."""
    processed = df[df["status"].isin(["SUCCESS", "FAILED"])].copy()

    survey = processed[processed["source_type"] == "SURVEY"].copy()
    arrival_valid = survey["arrival"].dropna()
    nps_valid = survey["nps"].dropna()
    csat_valid = survey["csat"].dropna()
    ces_valid = survey["ces"].dropna()

    sat_llegada = _safe_percentage((arrival_valid >= 4).sum(), len(arrival_valid))

    promoters = (nps_valid >= 9).sum()
    detractors = (nps_valid <= 6).sum()
    nps_score = _safe_percentage(promoters, len(nps_valid)) - _safe_percentage(
        detractors, len(nps_valid)
    )

    csat_score = _safe_percentage((csat_valid >= 4).sum(), len(csat_valid))
    ces_score = float(ces_valid.mean()) if len(ces_valid) else 0.0

    inconsistency_total = processed["inconsistency_flag"].fillna(0).sum()
    inconsistency_rate = _safe_percentage(inconsistency_total, len(processed))

    return {
        "sat_llegada": round(sat_llegada, 2),
        "nps": round(nps_score, 2),
        "csat": round(csat_score, 2),
        "ces": round(ces_score, 2),
        "tasa_inconsistencias": round(inconsistency_rate, 2),
    }


def build_comparative_kpi_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla para resumen ejecutivo WEB vs SURVEY."""
    processed = df[df["status"].isin(["SUCCESS", "FAILED"])].copy()
    web = processed[processed["source_type"] == "WEB"].copy()
    survey = processed[processed["source_type"] == "SURVEY"].copy()

    web_positive = _safe_percentage((web["sentiment"] == "Positivo").sum(), len(web))
    survey_positive = _safe_percentage(
        (survey["sentiment"] == "Positivo").sum(), len(survey)
    )

    web_inconsistency = _safe_percentage(
        web["inconsistency_flag"].fillna(0).sum(),
        len(web),
    )
    survey_inconsistency = _safe_percentage(
        survey["inconsistency_flag"].fillna(0).sum(),
        len(survey),
    )

    # KPIs específicos de encuestas (no aplican a WEB).
    sat_llegada = _safe_percentage((survey["arrival"].dropna() >= 4).sum(), survey["arrival"].dropna().shape[0])

    nps_valid = survey["nps"].dropna()
    nps_score = _safe_percentage((nps_valid >= 9).sum(), len(nps_valid)) - _safe_percentage(
        (nps_valid <= 6).sum(), len(nps_valid)
    )

    csat_valid = survey["csat"].dropna()
    csat_score = _safe_percentage((csat_valid >= 4).sum(), len(csat_valid))
    ces_score = float(survey["ces"].dropna().mean()) if survey["ces"].dropna().shape[0] else 0.0

    rows = [
        ["Volumen", len(web), len(survey)],
        ["% Sentimiento Positivo", round(web_positive, 2), round(survey_positive, 2)],
        ["% Inconsistencias", round(web_inconsistency, 2), round(survey_inconsistency, 2)],
        ["Sat. Llegada", "N/A", round(sat_llegada, 2)],
        ["NPS", "N/A", round(nps_score, 2)],
        ["CSAT", "N/A", round(csat_score, 2)],
        ["CES", "N/A", round(ces_score, 2)],
    ]

    return pd.DataFrame(rows, columns=["KPI", "WEB", "SURVEY"])


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Conteo de sentimiento por fuente."""
    processed = df[df["status"] == "SUCCESS"].copy()
    if processed.empty:
        return pd.DataFrame(columns=["source_type", "sentiment", "count"])

    grouped = (
        processed.groupby(["source_type", "sentiment"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    return grouped.sort_values(["source_type", "sentiment"], ascending=[True, True])


def topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Conteo de tópicos por fuente."""
    processed = df[df["status"] == "SUCCESS"].copy()
    if processed.empty:
        return pd.DataFrame(columns=["source_type", "topic", "count"])

    grouped = (
        processed.groupby(["source_type", "topic"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    return grouped.sort_values(["source_type", "count"], ascending=[True, False])


def temporal_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Evolución temporal del volumen por fuente."""
    if df.empty:
        return pd.DataFrame(columns=["date", "source_type", "count"])

    temp = df.copy()
    temp["date"] = pd.to_datetime(temp["date"], errors="coerce")
    temp = temp.dropna(subset=["date"])

    grouped = (
        temp.groupby([temp["date"].dt.date, "source_type"], dropna=False)
        .size()
        .reset_index(name="count")
        .rename(columns={"date": "day"})
    )
    grouped = grouped.rename(columns={grouped.columns[0]: "date"})
    return grouped.sort_values("date", ascending=True)


def gap_analysis_summary(df: pd.DataFrame) -> dict[str, str | float]:
    """Comparativa cualitativa entre WEB y SURVEY."""
    processed = df[df["status"] == "SUCCESS"].copy()
    if processed.empty:
        return {
            "brecha_sentimiento": 0.0,
            "topico_web": "N/D",
            "topico_survey": "N/D",
            "diagnostico": "No hay datos procesados para calcular brechas.",
        }

    web = processed[processed["source_type"] == "WEB"]
    survey = processed[processed["source_type"] == "SURVEY"]

    web_pos = _safe_percentage((web["sentiment"] == "Positivo").sum(), len(web))
    survey_pos = _safe_percentage((survey["sentiment"] == "Positivo").sum(), len(survey))
    brecha = round(web_pos - survey_pos, 2)

    topico_web = (
        web["topic"].value_counts().idxmax() if not web.empty and not web["topic"].isna().all() else "N/D"
    )
    topico_survey = (
        survey["topic"].value_counts().idxmax()
        if not survey.empty and not survey["topic"].isna().all()
        else "N/D"
    )

    if brecha > 10:
        diagnostico = (
            "Las reseñas WEB muestran una percepción significativamente mejor que la operación interna."
        )
    elif brecha < -10:
        diagnostico = (
            "Las encuestas internas reflejan mejor experiencia que la reputación pública en WEB."
        )
    else:
        diagnostico = "La percepción entre WEB y SURVEY es relativamente consistente."

    return {
        "brecha_sentimiento": brecha,
        "topico_web": topico_web,
        "topico_survey": topico_survey,
        "diagnostico": diagnostico,
    }


def automatic_insights(df: pd.DataFrame) -> list[str]:
    """Genera conclusiones automáticas para UI y PDF."""
    processed = df[df["status"] == "SUCCESS"].copy()
    if processed.empty:
        return ["No hay análisis NLP exitosos para generar insights."]

    summary = gap_analysis_summary(df)
    by_source = (
        processed.groupby("source_type")["inconsistency_flag"].mean().fillna(0) * 100
    ).round(2)

    web_inc = float(by_source.get("WEB", 0.0))
    survey_inc = float(by_source.get("SURVEY", 0.0))

    insights = [
        f"Brecha de sentimiento positivo WEB-SURVEY: {summary['brecha_sentimiento']} puntos.",
        f"Tópico principal en WEB: {summary['topico_web']}.",
        f"Tópico principal en SURVEY: {summary['topico_survey']}.",
        f"Inconsistencias detectadas WEB: {web_inc}% vs SURVEY: {survey_inc}%.",
    ]
    return insights
