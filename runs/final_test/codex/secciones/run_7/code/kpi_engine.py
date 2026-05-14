from typing import Any

import pandas as pd


def _safe_pct(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float((numerator / denominator) * 100.0)


def _safe_mean(series: pd.Series) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return 0.0
    return float(clean.mean())


def calculate_survey_kpis(survey_df: pd.DataFrame) -> dict[str, float]:
    if survey_df is None or survey_df.empty:
        return {
            "sat_llegada": 0.0,
            "nps": 0.0,
            "csat": 0.0,
            "ces": 0.0,
        }

    work = survey_df.copy()
    work["NPS"] = pd.to_numeric(work.get("NPS"), errors="coerce")
    work["CSAT"] = pd.to_numeric(work.get("CSAT"), errors="coerce")
    work["Llegada"] = pd.to_numeric(work.get("Llegada"), errors="coerce")

    llegada_valid = work["Llegada"].dropna()
    sat_llegada = _safe_pct((llegada_valid >= 4).sum(), len(llegada_valid))

    nps_valid = work["NPS"].dropna()
    promoters_pct = _safe_pct((nps_valid >= 9).sum(), len(nps_valid))
    detractors_pct = _safe_pct((nps_valid <= 6).sum(), len(nps_valid))
    nps = float(promoters_pct - detractors_pct)

    csat_valid = work["CSAT"].dropna()
    csat = _safe_pct((csat_valid >= 4).sum(), len(csat_valid))

    # CES como promedio en escala 1-5; se usa Llegada como proxy operativo.
    ces = _safe_mean(llegada_valid)

    return {
        "sat_llegada": sat_llegada,
        "nps": nps,
        "csat": csat,
        "ces": ces,
    }


def calculate_inconsistency_rate(analysis_df: pd.DataFrame) -> float:
    if analysis_df is None or analysis_df.empty:
        return 0.0
    work = analysis_df.copy()
    flags = pd.to_numeric(work.get("inconsistency_flag"), errors="coerce").fillna(0)
    total = len(flags)
    return _safe_pct((flags == 1).sum(), total)


def sentiment_distribution(analysis_df: pd.DataFrame) -> pd.DataFrame:
    if analysis_df is None or analysis_df.empty:
        return pd.DataFrame(columns=["sentiment", "count", "source_type"])
    work = analysis_df.copy()
    valid = work[work["status"] == "SUCCESS"]
    grouped = (
        valid.groupby(["source_type", "sentiment"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["source_type", "sentiment"])
    )
    return grouped


def topic_distribution(analysis_df: pd.DataFrame) -> pd.DataFrame:
    if analysis_df is None or analysis_df.empty:
        return pd.DataFrame(columns=["topic", "count", "source_type"])
    work = analysis_df.copy()
    valid = work[work["status"] == "SUCCESS"]
    grouped = (
        valid.groupby(["source_type", "topic"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["source_type", "count"], ascending=[True, False])
    )
    return grouped


def temporal_volume(analysis_df: pd.DataFrame) -> pd.DataFrame:
    if analysis_df is None or analysis_df.empty:
        return pd.DataFrame(columns=["date", "source_type", "count"])
    work = analysis_df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date"])
    grouped = (
        work.groupby([work["date"].dt.date, "source_type"], dropna=False)
        .size()
        .reset_index(name="count")
        .rename(columns={"date": "fecha"})
    )
    grouped["fecha"] = pd.to_datetime(grouped["fecha"], errors="coerce")
    return grouped.sort_values("fecha")


def web_survey_kpi_table(analysis_df: pd.DataFrame, survey_df: pd.DataFrame) -> pd.DataFrame:
    survey_kpis = calculate_survey_kpis(survey_df)

    web = analysis_df[analysis_df["source_type"] == "WEB"] if analysis_df is not None and not analysis_df.empty else pd.DataFrame()
    survey = analysis_df[analysis_df["source_type"] == "SURVEY"] if analysis_df is not None and not analysis_df.empty else pd.DataFrame()

    def positive_pct(df: pd.DataFrame) -> float:
        if df.empty:
            return 0.0
        valid = df[df["status"] == "SUCCESS"]
        if valid.empty:
            return 0.0
        return _safe_pct((valid["sentiment"] == "Positivo").sum(), len(valid))

    def inconsistency_pct(df: pd.DataFrame) -> float:
        if df.empty:
            return 0.0
        return _safe_pct((df["inconsistency_flag"] == 1).sum(), len(df))

    rows = [
        {"KPI": "% Sentimiento Positivo", "Web": positive_pct(web), "Encuestas": positive_pct(survey)},
        {"KPI": "Tasa de Inconsistencias", "Web": inconsistency_pct(web), "Encuestas": inconsistency_pct(survey)},
        {"KPI": "Sat. Llegada", "Web": 0.0, "Encuestas": survey_kpis["sat_llegada"]},
        {"KPI": "NPS", "Web": 0.0, "Encuestas": survey_kpis["nps"]},
        {"KPI": "CSAT", "Web": 0.0, "Encuestas": survey_kpis["csat"]},
        {"KPI": "CES", "Web": 0.0, "Encuestas": survey_kpis["ces"]},
    ]
    return pd.DataFrame(rows)


def gap_analysis(analysis_df: pd.DataFrame) -> dict[str, Any]:
    if analysis_df is None or analysis_df.empty:
        return {
            "gap_sentimiento_pp": 0.0,
            "topico_web": "N/D",
            "topico_encuestas": "N/D",
        }

    valid = analysis_df[analysis_df["status"] == "SUCCESS"].copy()
    if valid.empty:
        return {
            "gap_sentimiento_pp": 0.0,
            "topico_web": "N/D",
            "topico_encuestas": "N/D",
        }

    def positive_pct_by_source(source: str) -> float:
        src = valid[valid["source_type"] == source]
        if src.empty:
            return 0.0
        return _safe_pct((src["sentiment"] == "Positivo").sum(), len(src))

    web_pos = positive_pct_by_source("WEB")
    survey_pos = positive_pct_by_source("SURVEY")
    gap_pp = web_pos - survey_pos

    topic_counts = (
        valid.groupby(["source_type", "topic"])
        .size()
        .reset_index(name="count")
        .sort_values(["source_type", "count"], ascending=[True, False])
    )
    topico_web = "N/D"
    topico_encuestas = "N/D"
    if not topic_counts.empty:
        web_topics = topic_counts[topic_counts["source_type"] == "WEB"]
        survey_topics = topic_counts[topic_counts["source_type"] == "SURVEY"]
        if not web_topics.empty:
            topico_web = str(web_topics.iloc[0]["topic"])
        if not survey_topics.empty:
            topico_encuestas = str(survey_topics.iloc[0]["topic"])

    return {
        "gap_sentimiento_pp": float(gap_pp),
        "topico_web": topico_web,
        "topico_encuestas": topico_encuestas,
    }


def auto_insights(analysis_df: pd.DataFrame, survey_df: pd.DataFrame) -> list[str]:
    kpi_table = web_survey_kpi_table(analysis_df, survey_df)
    gaps = gap_analysis(analysis_df)
    insights: list[str] = []

    pos_row = kpi_table[kpi_table["KPI"] == "% Sentimiento Positivo"].iloc[0]
    diff_pos = float(pos_row["Web"] - pos_row["Encuestas"])
    insights.append(
        f"El sentimiento positivo público difiere en {abs(diff_pos):.1f} pp entre reseñas web y encuestas internas."
    )
    insights.append(
        f"El tópico dominante en WEB es {gaps['topico_web']}, mientras que en SURVEY predomina {gaps['topico_encuestas']}."
    )
    insights.append(
        f"La tasa total de inconsistencias del corpus es {calculate_inconsistency_rate(analysis_df):.1f}%."
    )

    survey_kpis = calculate_survey_kpis(survey_df)
    insights.append(
        "Indicadores internos: "
        f"Sat. Llegada {survey_kpis['sat_llegada']:.1f}%, "
        f"NPS {survey_kpis['nps']:.1f}, "
        f"CSAT {survey_kpis['csat']:.1f}%, "
        f"CES {survey_kpis['ces']:.2f}."
    )
    return insights

