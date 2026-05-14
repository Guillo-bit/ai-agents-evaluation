"""Cálculo de KPIs hoteleros exclusivamente con pandas."""

import pandas as pd


def compute_kpis(df: pd.DataFrame) -> dict:
    """Calcula todos los KPIs sobre el DataFrame unificado.

    Espera columnas: rating, source_type, sentiment, inconsistency_flag.
    Para encuestas, rating mapea a CSAT y se necesitan columnas NPS y Llegada
    originales (inyectadas desde el CSV original cuando estén disponibles).
    """
    result = {}

    if df.empty:
        return {
            "sat_llegada": 0.0,
            "nps": 0.0,
            "csat": 0.0,
            "ces": 0.0,
            "tasa_inconsistencias": 0.0,
            "total_registros": 0,
            "total_web": 0,
            "total_survey": 0,
            "sentiment_distribution": {},
            "topic_distribution": {},
        }

    total = len(df)
    web = df[df["source_type"] == "WEB"]
    survey = df[df["source_type"] == "SURVEY"]

    # --- CSAT: % de respuestas con rating >= 4 ---
    rated = df[df["rating"].notna()]
    if len(rated) > 0:
        csat = (rated["rating"] >= 4).sum() / len(rated) * 100
    else:
        csat = 0.0

    # --- NPS: usar rating de encuestas como proxy NPS (escala 0-10) ---
    # Las encuestas almacenan NPS en source_name como metadato
    # Usamos un approach: si hay columna nps_score, la usamos
    if "nps_score" in df.columns:
        nps_data = df[df["nps_score"].notna()]["nps_score"]
    else:
        nps_data = pd.Series(dtype=float)

    if len(nps_data) > 0:
        promoters = (nps_data >= 9).sum()
        detractors = (nps_data <= 6).sum()
        nps = (promoters / len(nps_data) - detractors / len(nps_data)) * 100
    else:
        nps = 0.0

    # --- Satisfacción de Llegada: % >= 4 en escala Llegada ---
    if "llegada_score" in df.columns:
        llegada_data = df[df["llegada_score"].notna()]["llegada_score"]
    else:
        llegada_data = pd.Series(dtype=float)

    if len(llegada_data) > 0:
        sat_llegada = (llegada_data >= 4).sum() / len(llegada_data) * 100
    else:
        sat_llegada = 0.0

    # --- CES: promedio aritmético escala 1-5 ---
    ratings_1_5 = rated[rated["rating"].between(1, 5)]["rating"]
    if len(ratings_1_5) > 0:
        ces = ratings_1_5.mean()
    else:
        ces = 0.0

    # --- Tasa de inconsistencias ---
    processed = df[df["status"] == "SUCCESS"]
    if len(processed) > 0:
        tasa_incon = processed["inconsistency_flag"].sum() / len(processed) * 100
    else:
        tasa_incon = 0.0

    # --- Distribuciones ---
    sentiment_dist = {}
    if "sentiment" in df.columns:
        sentiment_counts = df[df["sentiment"].notna()]["sentiment"].value_counts()
        sentiment_dist = sentiment_counts.to_dict()

    topic_dist = {}
    if "topic" in df.columns:
        topic_counts = df[df["topic"].notna()]["topic"].value_counts()
        topic_dist = topic_counts.to_dict()

    # --- Distribuciones por source_type ---
    web_sentiment = {}
    survey_sentiment = {}
    if "sentiment" in df.columns:
        web_proc = web[web["sentiment"].notna()]
        survey_proc = survey[survey["sentiment"].notna()]
        if len(web_proc) > 0:
            web_sentiment = web_proc["sentiment"].value_counts().to_dict()
        if len(survey_proc) > 0:
            survey_sentiment = survey_proc["sentiment"].value_counts().to_dict()

    web_topic = {}
    survey_topic = {}
    if "topic" in df.columns:
        web_proc = web[web["topic"].notna()]
        survey_proc = survey[survey["topic"].notna()]
        if len(web_proc) > 0:
            web_topic = web_proc["topic"].value_counts().to_dict()
        if len(survey_proc) > 0:
            survey_topic = survey_proc["topic"].value_counts().to_dict()

    return {
        "sat_llegada": round(sat_llegada, 2),
        "nps": round(nps, 2),
        "csat": round(csat, 2),
        "ces": round(ces, 2),
        "tasa_inconsistencias": round(tasa_incon, 2),
        "total_registros": total,
        "total_web": len(web),
        "total_survey": len(survey),
        "sentiment_distribution": sentiment_dist,
        "topic_distribution": topic_dist,
        "web_sentiment": web_sentiment,
        "survey_sentiment": survey_sentiment,
        "web_topic": web_topic,
        "survey_topic": survey_topic,
    }


def get_gap_analysis(df: pd.DataFrame) -> list[dict]:
    """Compara sentimiento y tópicos entre WEB y SURVEY."""
    gaps = []
    processed = df[df["sentiment"].notna()]
    if processed.empty:
        return gaps

    web = processed[processed["source_type"] == "WEB"]
    survey = processed[processed["source_type"] == "SURVEY"]

    if web.empty or survey.empty:
        return gaps

    # Gap de sentimiento
    for sent in ["Positivo", "Neutral", "Negativo"]:
        web_pct = (web["sentiment"] == sent).sum() / len(web) * 100 if len(web) > 0 else 0
        surv_pct = (survey["sentiment"] == sent).sum() / len(survey) * 100 if len(survey) > 0 else 0
        gap = web_pct - surv_pct
        gaps.append({
            "dimension": "Sentimiento",
            "categoria": sent,
            "web_pct": round(web_pct, 1),
            "survey_pct": round(surv_pct, 1),
            "gap": round(gap, 1),
        })

    # Gap de tópicos
    all_topics = set(web["topic"].dropna().unique()) | set(survey["topic"].dropna().unique())
    for topic in sorted(all_topics):
        web_pct = (web["topic"] == topic).sum() / len(web) * 100 if len(web) > 0 else 0
        surv_pct = (survey["topic"] == topic).sum() / len(survey) * 100 if len(survey) > 0 else 0
        gap = web_pct - surv_pct
        gaps.append({
            "dimension": "Tópico",
            "categoria": topic,
            "web_pct": round(web_pct, 1),
            "survey_pct": round(surv_pct, 1),
            "gap": round(gap, 1),
        })

    return gaps
