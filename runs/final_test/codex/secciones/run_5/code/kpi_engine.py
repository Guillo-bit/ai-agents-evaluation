from typing import Any

import pandas as pd


def rows_to_dataframe(rows: list[Any]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=[
                "id",
                "text",
                "rating",
                "date",
                "source_name",
                "source_type",
                "sentiment",
                "topic",
                "confidence",
                "inconsistency_flag",
                "status",
                "nps",
                "csat",
                "llegada",
                "ces",
            ]
        )

    normalized_rows = []
    for row in rows:
        if isinstance(row, dict):
            normalized_rows.append(row)
        else:
            normalized_rows.append(dict(row))
    df = pd.DataFrame(normalized_rows)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values("date", ascending=True)
    return df


def _safe_pct(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float((numerator / denominator) * 100.0)


def _source_df(df: pd.DataFrame, source_type: str) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    return df[df["source_type"] == source_type].copy()


def calculate_core_kpis(df: pd.DataFrame) -> dict[str, float]:
    survey_df = _source_df(df, "SURVEY")
    processed_df = df[df["status"] == "SUCCESS"].copy() if "status" in df.columns else df.copy()

    llegada_valid = survey_df["llegada"].dropna() if "llegada" in survey_df.columns else pd.Series(dtype=float)
    sat_llegada = _safe_pct((llegada_valid >= 4).sum(), len(llegada_valid))

    nps_valid = survey_df["nps"].dropna() if "nps" in survey_df.columns else pd.Series(dtype=float)
    nps_promoters = _safe_pct((nps_valid >= 9).sum(), len(nps_valid))
    nps_detractors = _safe_pct((nps_valid <= 6).sum(), len(nps_valid))
    nps_value = nps_promoters - nps_detractors

    csat_valid = survey_df["csat"].dropna() if "csat" in survey_df.columns else pd.Series(dtype=float)
    csat_value = _safe_pct((csat_valid >= 4).sum(), len(csat_valid))

    ces_valid = survey_df["ces"].dropna() if "ces" in survey_df.columns else pd.Series(dtype=float)
    ces_value = float(ces_valid.mean()) if len(ces_valid) > 0 else 0.0

    inconsistency_total = (
        pd.to_numeric(processed_df["inconsistency_flag"], errors="coerce").fillna(0).sum()
        if "inconsistency_flag" in processed_df.columns
        else 0.0
    )
    inconsistency_rate = _safe_pct(float(inconsistency_total), float(len(processed_df)))

    return {
        "sat_llegada": round(sat_llegada, 2),
        "nps": round(nps_value, 2),
        "csat": round(csat_value, 2),
        "ces": round(ces_value, 2),
        "inconsistency_rate": round(inconsistency_rate, 2),
    }


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "sentiment" not in df.columns:
        return pd.DataFrame(columns=["source_type", "sentiment", "count"])
    filtered = df[df["status"] == "SUCCESS"].copy()
    grouped = (
        filtered.groupby(["source_type", "sentiment"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["source_type", "count"], ascending=[True, False])
    )
    return grouped


def topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "topic" not in df.columns:
        return pd.DataFrame(columns=["source_type", "topic", "count"])
    filtered = df[df["status"] == "SUCCESS"].copy()
    grouped = (
        filtered.groupby(["source_type", "topic"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["source_type", "count"], ascending=[True, False])
    )
    return grouped


def temporal_volume(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["date", "source_type", "count"])
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.date
    grouped = (
        work.groupby(["date", "source_type"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values("date", ascending=True)
    )
    return grouped


def kpi_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    web_df = _source_df(df, "WEB")
    survey_df = _source_df(df, "SURVEY")

    def _neg_pct(input_df: pd.DataFrame) -> float:
        success = input_df[input_df["status"] == "SUCCESS"].copy()
        if success.empty:
            return 0.0
        return round(_safe_pct((success["sentiment"] == "Negativo").sum(), len(success)), 2)

    def _incons_pct(input_df: pd.DataFrame) -> float:
        success = input_df[input_df["status"] == "SUCCESS"].copy()
        if success.empty:
            return 0.0
        return round(_safe_pct(success["inconsistency_flag"].fillna(0).sum(), len(success)), 2)

    survey_llegada = survey_df["llegada"].dropna() if "llegada" in survey_df.columns else pd.Series(dtype=float)
    survey_nps = survey_df["nps"].dropna() if "nps" in survey_df.columns else pd.Series(dtype=float)
    survey_csat = survey_df["csat"].dropna() if "csat" in survey_df.columns else pd.Series(dtype=float)
    survey_ces = survey_df["ces"].dropna() if "ces" in survey_df.columns else pd.Series(dtype=float)

    sat_llegada = round(_safe_pct((survey_llegada >= 4).sum(), len(survey_llegada)), 2)
    nps = round(
        _safe_pct((survey_nps >= 9).sum(), len(survey_nps))
        - _safe_pct((survey_nps <= 6).sum(), len(survey_nps)),
        2,
    )
    csat = round(_safe_pct((survey_csat >= 4).sum(), len(survey_csat)), 2)
    ces = round(float(survey_ces.mean()), 2) if len(survey_ces) > 0 else 0.0

    table = pd.DataFrame(
        [
            {"KPI": "Volumen de comentarios", "Web": int(len(web_df)), "Encuestas": int(len(survey_df))},
            {"KPI": "Sentimiento negativo (%)", "Web": _neg_pct(web_df), "Encuestas": _neg_pct(survey_df)},
            {"KPI": "Inconsistencias (%)", "Web": _incons_pct(web_df), "Encuestas": _incons_pct(survey_df)},
            {"KPI": "Sat. Llegada (%)", "Web": "N/A", "Encuestas": sat_llegada},
            {"KPI": "NPS", "Web": "N/A", "Encuestas": nps},
            {"KPI": "CSAT (%)", "Web": "N/A", "Encuestas": csat},
            {"KPI": "CES (1-5)", "Web": "N/A", "Encuestas": ces},
        ]
    )
    return table


def gap_analysis(df: pd.DataFrame) -> dict[str, Any]:
    web_df = _source_df(df, "WEB")
    survey_df = _source_df(df, "SURVEY")
    web_success = web_df[web_df["status"] == "SUCCESS"].copy()
    survey_success = survey_df[survey_df["status"] == "SUCCESS"].copy()

    web_neg = _safe_pct((web_success["sentiment"] == "Negativo").sum(), len(web_success)) if not web_success.empty else 0.0
    survey_neg = (
        _safe_pct((survey_success["sentiment"] == "Negativo").sum(), len(survey_success))
        if not survey_success.empty
        else 0.0
    )
    gap_neg = round(web_neg - survey_neg, 2)

    web_top_topic = (
        web_success["topic"].value_counts(dropna=True).idxmax() if not web_success.empty else "Sin datos"
    )
    survey_top_topic = (
        survey_success["topic"].value_counts(dropna=True).idxmax() if not survey_success.empty else "Sin datos"
    )

    return {
        "web_neg_pct": round(web_neg, 2),
        "survey_neg_pct": round(survey_neg, 2),
        "negative_gap_web_minus_survey": gap_neg,
        "web_top_topic": str(web_top_topic),
        "survey_top_topic": str(survey_top_topic),
    }


def automatic_insights(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return ["No hay datos para generar insights automáticos."]

    gap = gap_analysis(df)
    kpis = calculate_core_kpis(df)
    insights = []

    if gap["negative_gap_web_minus_survey"] > 5:
        insights.append(
            "La reputación pública refleja más fricción que la operación interna; conviene priorizar acciones visibles para huéspedes."
        )
    elif gap["negative_gap_web_minus_survey"] < -5:
        insights.append(
            "Las encuestas internas muestran más fricción que las reseñas públicas; existe riesgo de problemas no visibles en canales web."
        )
    else:
        insights.append("La brecha de sentimiento negativo entre WEB y SURVEY es acotada y relativamente estable.")

    insights.append(
        f"El tópico más frecuente en WEB es '{gap['web_top_topic']}', mientras que en SURVEY domina '{gap['survey_top_topic']}'."
    )
    insights.append(
        f"NPS actual: {kpis['nps']:.2f}, CSAT: {kpis['csat']:.2f}%, Satisfacción de llegada: {kpis['sat_llegada']:.2f}%."
    )
    insights.append(
        f"La tasa global de inconsistencias es {kpis['inconsistency_rate']:.2f}%, útil para detectar sesgo en puntuaciones."
    )

    return insights


def strategic_recommendations(df: pd.DataFrame) -> list[str]:
    gap = gap_analysis(df)
    recommendations = [
        "Estandarizar el protocolo de check-in/out con metas de tiempo por turno y monitoreo semanal.",
        "Implementar auditorías de limpieza por piso con checklist digital y control de desvíos en 24 horas.",
        "Diseñar coaching de staff en resolución de quejas para reducir sentimiento negativo en canales públicos.",
        "Integrar un comité mensual WEB vs SURVEY para convertir brechas en planes de acción con responsables y fechas.",
    ]

    if gap["web_top_topic"] == "Precio":
        recommendations[2] = (
            "Reforzar la comunicación de valor (beneficios incluidos y comparativa competitiva) para mitigar percepción de precio."
        )
    if gap["survey_top_topic"] == "Check-in/out":
        recommendations[0] = (
            "Rediseñar el flujo de llegada/salida con pre check-in digital y asignación dinámica de personal en horas pico."
        )
    return recommendations


def numeric_summary_for_pdf(df: pd.DataFrame) -> dict[str, Any]:
    kpis = calculate_core_kpis(df)
    gap = gap_analysis(df)
    return {"kpis": kpis, "gap": gap}
