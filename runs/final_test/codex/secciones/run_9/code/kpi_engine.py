import pandas as pd


def load_analysis_dataframe(conn) -> pd.DataFrame:
    query = """
        SELECT
            uf.id AS unified_id,
            uf.date,
            uf.source_type,
            uf.source_name,
            uf.rating,
            uf.text,
            pa.sentiment,
            pa.topic,
            pa.confidence,
            pa.inconsistency_flag,
            pa.status
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        ORDER BY uf.date ASC, uf.id ASC
    """
    return pd.read_sql_query(query, conn)


def load_survey_metrics_dataframe(conn) -> pd.DataFrame:
    query = """
        SELECT
            uf.hash,
            uf.date,
            uf.source_name,
            sm.nps,
            sm.csat,
            sm.llegada
        FROM unified_feedback uf
        JOIN survey_metrics sm ON sm.hash = uf.hash
        WHERE uf.source_type = 'SURVEY'
        ORDER BY uf.date ASC, uf.id ASC
    """
    return pd.read_sql_query(query, conn)


def _safe_pct(mask: pd.Series) -> float:
    if mask.empty:
        return 0.0
    return float(mask.mean() * 100)


def compute_kpis(df_analysis: pd.DataFrame, df_survey: pd.DataFrame) -> dict:
    if df_analysis.empty:
        return {
            "global": {},
            "web": {},
            "survey": {},
            "comparativa": pd.DataFrame(columns=["KPI", "WEB", "SURVEY"]),
            "insights": [],
        }

    df_done = df_analysis[df_analysis["status"] == "SUCCESS"].copy()
    df_web = df_done[df_done["source_type"] == "WEB"].copy()
    df_survey_analysis = df_done[df_done["source_type"] == "SURVEY"].copy()

    total_done = len(df_done)
    inconsistency_rate_total = (
        float(df_done["inconsistency_flag"].fillna(0).astype(float).mean() * 100) if total_done else 0.0
    )

    # KPIs de encuesta con pandas exclusivo
    df_survey_metric = df_survey.copy()
    for col in ["nps", "csat", "llegada"]:
        if col in df_survey_metric.columns:
            df_survey_metric[col] = pd.to_numeric(df_survey_metric[col], errors="coerce")

    total_surveys = len(df_survey_metric)
    sat_llegada = _safe_pct(df_survey_metric["llegada"] >= 4) if total_surveys else 0.0
    promoters = _safe_pct(df_survey_metric["nps"] >= 9) if total_surveys else 0.0
    detractors = _safe_pct(df_survey_metric["nps"] <= 6) if total_surveys else 0.0
    nps_score = promoters - detractors
    csat_score = _safe_pct(df_survey_metric["csat"] >= 4) if total_surveys else 0.0
    ces_score = float(df_survey_metric["llegada"].mean()) if total_surveys else 0.0

    web_inconsistency = float(df_web["inconsistency_flag"].fillna(0).astype(float).mean() * 100) if len(df_web) else 0.0
    survey_inconsistency = (
        float(df_survey_analysis["inconsistency_flag"].fillna(0).astype(float).mean() * 100)
        if len(df_survey_analysis)
        else 0.0
    )

    web_avg_rating = float(pd.to_numeric(df_web["rating"], errors="coerce").mean()) if len(df_web) else 0.0
    survey_avg_rating = (
        float(pd.to_numeric(df_survey_analysis["rating"], errors="coerce").mean()) if len(df_survey_analysis) else 0.0
    )

    comparativa = pd.DataFrame(
        [
            {"KPI": "Calificación Promedio", "WEB": web_avg_rating, "SURVEY": survey_avg_rating},
            {"KPI": "Tasa de Inconsistencias (%)", "WEB": web_inconsistency, "SURVEY": survey_inconsistency},
            {"KPI": "Satisfacción de Llegada (%)", "WEB": None, "SURVEY": sat_llegada},
            {"KPI": "NPS", "WEB": None, "SURVEY": nps_score},
            {"KPI": "CSAT (%)", "WEB": None, "SURVEY": csat_score},
            {"KPI": "CES (1-5)", "WEB": None, "SURVEY": ces_score},
        ]
    )

    insights = build_gap_insights(df_web=df_web, df_survey=df_survey_analysis, nps_score=nps_score, csat_score=csat_score)

    return {
        "global": {
            "total_registros_procesados": int(total_done),
            "tasa_inconsistencias": round(inconsistency_rate_total, 2),
        },
        "web": {
            "total": int(len(df_web)),
            "rating_promedio": round(web_avg_rating, 2),
            "inconsistencias_pct": round(web_inconsistency, 2),
        },
        "survey": {
            "total": int(len(df_survey_analysis)),
            "rating_promedio": round(survey_avg_rating, 2),
            "sat_llegada_pct": round(sat_llegada, 2),
            "nps": round(nps_score, 2),
            "csat_pct": round(csat_score, 2),
            "ces": round(ces_score, 2),
            "inconsistencias_pct": round(survey_inconsistency, 2),
        },
        "comparativa": comparativa,
        "insights": insights,
    }


def build_gap_insights(df_web: pd.DataFrame, df_survey: pd.DataFrame, nps_score: float, csat_score: float) -> list[str]:
    insights = []
    if df_web.empty and df_survey.empty:
        return ["No hay suficientes datos procesados para generar insights."]

    web_neg_pct = _safe_pct(df_web["sentiment"] == "Negativo") if len(df_web) else 0.0
    survey_neg_pct = _safe_pct(df_survey["sentiment"] == "Negativo") if len(df_survey) else 0.0
    gap_neg = web_neg_pct - survey_neg_pct

    web_top_topic = df_web["topic"].mode().iloc[0] if len(df_web) and not df_web["topic"].dropna().empty else "N/D"
    survey_top_topic = (
        df_survey["topic"].mode().iloc[0] if len(df_survey) and not df_survey["topic"].dropna().empty else "N/D"
    )

    insights.append(
        f"Brecha de negatividad WEB vs SURVEY: {gap_neg:.2f} pp (WEB={web_neg_pct:.2f}% | SURVEY={survey_neg_pct:.2f}%)."
    )
    insights.append(f"Tópico dominante WEB: {web_top_topic}. Tópico dominante SURVEY: {survey_top_topic}.")
    insights.append(f"Señales internas: NPS={nps_score:.2f} y CSAT={csat_score:.2f}%.")

    if gap_neg > 10:
        insights.append(
            "La percepción pública es significativamente peor que la interna; priorizar acciones visibles de servicio."
        )
    elif gap_neg < -10:
        insights.append(
            "Las encuestas internas reportan más fricción que la web; reforzar escucha operativa en estancia."
        )
    else:
        insights.append("La brecha de percepción entre fuentes es moderada; mantener monitoreo semanal por tópico.")

    return insights
