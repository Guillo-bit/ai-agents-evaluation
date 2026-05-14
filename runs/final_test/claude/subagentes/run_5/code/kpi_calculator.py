import pandas as pd
from database import get_processed_feedback

def get_dataframe():
    """Converts processed feedback records to a pandas DataFrame."""
    rows = get_processed_feedback()
    if not rows:
        return pd.DataFrame()

    data = []
    for row in rows:
        data.append({
            "id": row["id"],
            "text": row["text"],
            "rating": row["rating"],
            "date": row["date"],
            "source_name": row["source_name"],
            "source_type": row["source_type"],
            "nps_score": row["nps_score"],
            "llegada_score": row["llegada_score"],
            "sentiment": row["sentiment"],
            "topic": row["topic"],
            "confidence": row["confidence"],
            "inconsistency_flag": row["inconsistency_flag"],
            "status": row["status"]
        })

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["nps_score"] = pd.to_numeric(df["nps_score"], errors="coerce")
    df["llegada_score"] = pd.to_numeric(df["llegada_score"], errors="coerce")
    return df


def calc_satisfaction_llegada(df):
    """Sat. Llegada: (count of llegada_score >= 4 in SURVEY) / total SURVEY * 100"""
    survey = df[df["source_type"] == "SURVEY"]
    survey_with_llegada = survey.dropna(subset=["llegada_score"])
    if survey_with_llegada.empty:
        return 0.0
    total = len(survey_with_llegada)
    satisfied = len(survey_with_llegada[survey_with_llegada["llegada_score"] >= 4])
    return round((satisfied / total) * 100, 1)


def calc_nps(df):
    """NPS: %Promotores (nps_score 9-10) - %Detractores (nps_score 0-6) for SURVEY source."""
    survey = df[df["source_type"] == "SURVEY"]
    survey_with_nps = survey.dropna(subset=["nps_score"])
    if survey_with_nps.empty:
        return 0.0
    total = len(survey_with_nps)
    promoters = len(survey_with_nps[survey_with_nps["nps_score"] >= 9])
    detractors = len(survey_with_nps[survey_with_nps["nps_score"] <= 6])
    nps = ((promoters - detractors) / total) * 100
    return round(nps, 1)


def calc_csat(df):
    """CSAT: % of responses with rating >= 4 (across all sources)."""
    if df.empty:
        return 0.0
    total = len(df)
    satisfied = len(df[df["rating"] >= 4])
    return round((satisfied / total) * 100, 1)


def calc_ces(df):
    """CES: arithmetic mean of rating on scale 1-5."""
    if df.empty:
        return 0.0
    return round(df["rating"].mean(), 2)


def calc_inconsistency_rate(df):
    """Tasa de inconsistencias: (total inconsistencies / total records) * 100."""
    if df.empty:
        return 0.0
    total = len(df)
    inconsistent = len(df[df["inconsistency_flag"] == 1])
    return round((inconsistent / total) * 100, 1)


def calc_all_kpis(df=None):
    """Calculates all KPIs. Returns a dict with all metrics."""
    if df is None:
        df = get_dataframe()

    if df.empty:
        return {
            "satisfaction_llegada": 0.0,
            "nps": 0.0,
            "csat": 0.0,
            "ces": 0.0,
            "inconsistency_rate": 0.0,
            "total_records": 0,
            "web_records": 0,
            "survey_records": 0,
        }

    return {
        "satisfaction_llegada": calc_satisfaction_llegada(df),
        "nps": calc_nps(df),
        "csat": calc_csat(df),
        "ces": calc_ces(df),
        "inconsistency_rate": calc_inconsistency_rate(df),
        "total_records": len(df),
        "web_records": len(df[df["source_type"] == "WEB"]),
        "survey_records": len(df[df["source_type"] == "SURVEY"]),
    }


def get_sentiment_distribution(df=None):
    """Returns sentiment counts by source_type."""
    if df is None:
        df = get_dataframe()
    if df.empty:
        return pd.DataFrame()
    return df.groupby(["source_type", "sentiment"]).size().reset_index(name="count")


def get_topic_distribution(df=None):
    """Returns topic counts by source_type."""
    if df is None:
        df = get_dataframe()
    if df.empty:
        return pd.DataFrame()
    return df.groupby(["source_type", "topic"]).size().reset_index(name="count")


def get_temporal_evolution(df=None):
    """Returns feedback volume over time grouped by month and source_type."""
    if df is None:
        df = get_dataframe()
    if df.empty:
        return pd.DataFrame()
    df_copy = df.copy()
    df_copy["month"] = df_copy["date"].dt.to_period("M").astype(str)
    return df_copy.groupby(["month", "source_type"]).size().reset_index(name="count")


def get_gap_analysis(df=None):
    """Compares sentiment and topic distributions between WEB and SURVEY sources."""
    if df is None:
        df = get_dataframe()
    if df.empty:
        return {}

    web = df[df["source_type"] == "WEB"]
    survey = df[df["source_type"] == "SURVEY"]

    analysis = {}

    # Sentiment comparison
    web_sentiment = web["sentiment"].value_counts(normalize=True) * 100 if not web.empty else pd.Series(dtype=float)
    survey_sentiment = survey["sentiment"].value_counts(normalize=True) * 100 if not survey.empty else pd.Series(dtype=float)

    sentiment_comparison = pd.DataFrame({
        "Web (%)": web_sentiment,
        "Encuestas (%)": survey_sentiment
    }).fillna(0).round(1)
    analysis["sentiment_comparison"] = sentiment_comparison

    # Topic comparison
    web_topics = web["topic"].value_counts(normalize=True) * 100 if not web.empty else pd.Series(dtype=float)
    survey_topics = survey["topic"].value_counts(normalize=True) * 100 if not survey.empty else pd.Series(dtype=float)

    topic_comparison = pd.DataFrame({
        "Web (%)": web_topics,
        "Encuestas (%)": survey_topics
    }).fillna(0).round(1)
    analysis["topic_comparison"] = topic_comparison

    # Average rating comparison
    if not web.empty:
        analysis["web_avg_rating"] = round(web["rating"].mean(), 2)
    else:
        analysis["web_avg_rating"] = 0.0

    if not survey.empty:
        analysis["survey_avg_rating"] = round(survey["rating"].mean(), 2)
    else:
        analysis["survey_avg_rating"] = 0.0

    # Inconsistency comparison
    web_incons = (web["inconsistency_flag"].sum() / len(web) * 100) if not web.empty else 0.0
    survey_incons = (survey["inconsistency_flag"].sum() / len(survey) * 100) if not survey.empty else 0.0
    analysis["web_inconsistency_rate"] = round(web_incons, 1)
    analysis["survey_inconsistency_rate"] = round(survey_incons, 1)

    return analysis


def generate_insights(df=None):
    """Generates automatic text insights based on data comparison."""
    if df is None:
        df = get_dataframe()
    if df.empty:
        return []

    insights = []
    gap = get_gap_analysis(df)
    kpis = calc_all_kpis(df)

    # Insight 1: NPS interpretation
    nps = kpis["nps"]
    if nps >= 50:
        insights.append(f"El NPS de {nps} indica una excelente lealtad de los huéspedes. Los promotores superan ampliamente a los detractores.")
    elif nps >= 0:
        insights.append(f"El NPS de {nps} es moderado. Existe oportunidad de convertir pasivos en promotores mediante mejoras específicas.")
    else:
        insights.append(f"El NPS de {nps} es negativo, lo que indica más detractores que promotores. Se requieren acciones correctivas urgentes.")

    # Insight 2: Sentiment gap between sources
    if "sentiment_comparison" in gap and not gap["sentiment_comparison"].empty:
        sent_comp = gap["sentiment_comparison"]
        if "Negativo" in sent_comp.index:
            web_neg = sent_comp.loc["Negativo", "Web (%)"] if "Web (%)" in sent_comp.columns else 0
            survey_neg = sent_comp.loc["Negativo", "Encuestas (%)"] if "Encuestas (%)" in sent_comp.columns else 0
            diff = abs(web_neg - survey_neg)
            if diff > 10:
                higher = "reseñas web" if web_neg > survey_neg else "encuestas internas"
                insights.append(f"Existe una brecha significativa ({diff:.1f}%) en sentimiento negativo entre fuentes. Las {higher} muestran mayor negatividad.")

    # Insight 3: Inconsistency rate
    incons_rate = kpis["inconsistency_rate"]
    if incons_rate > 15:
        insights.append(f"La tasa de inconsistencias ({incons_rate}%) es alta. Esto puede indicar problemas con la escala de valoración o expectativas divergentes.")
    elif incons_rate > 5:
        insights.append(f"La tasa de inconsistencias ({incons_rate}%) es moderada. Se recomienda revisar los casos flaggeados para identificar patrones.")
    else:
        insights.append(f"La tasa de inconsistencias ({incons_rate}%) es baja, indicando coherencia entre las valoraciones numéricas y los comentarios textuales.")

    # Insight 4: Top topic
    topic_dist = get_topic_distribution(df)
    if not topic_dist.empty:
        top_topic = topic_dist.groupby("topic")["count"].sum().idxmax()
        insights.append(f"El tópico más mencionado es '{top_topic}'. Se recomienda priorizar acciones de mejora en esta área.")

    # Insight 5: CSAT
    csat = kpis["csat"]
    if csat >= 80:
        insights.append(f"El CSAT de {csat}% refleja una satisfacción general alta. El hotel mantiene buenos estándares de servicio.")
    elif csat >= 60:
        insights.append(f"El CSAT de {csat}% indica satisfacción moderada. Hay espacio para mejorar la experiencia del huésped.")
    else:
        insights.append(f"El CSAT de {csat}% es bajo. Se requiere un plan de acción integral para mejorar la satisfacción del cliente.")

    return insights
