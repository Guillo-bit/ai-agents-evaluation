"""Cálculo de KPIs hoteleros exclusivamente con pandas."""

import pandas as pd
import database as db


def compute_kpis() -> dict:
    df_analysis = db.get_analysis_dataframe()
    df_feedback = db.get_feedback_dataframe()

    if df_analysis.empty:
        return {
            "total_registros": 0,
            "registros_web": 0,
            "registros_survey": 0,
            "sentiment_distribution": {},
            "topic_distribution": {},
            "inconsistency_rate": 0.0,
            "nps": None,
            "csat": None,
            "ces": None,
            "sat_llegada": None,
            "web_sentiment": {},
            "survey_sentiment": {},
            "web_topics": {},
            "survey_topics": {},
        }

    total = len(df_analysis)
    web_df = df_analysis[df_analysis["source_type"] == "WEB"]
    survey_df = df_analysis[df_analysis["source_type"] == "SURVEY"]

    sentiment_dist = df_analysis["sentiment"].value_counts().to_dict()
    topic_dist = df_analysis["topic"].value_counts().to_dict()

    inconsistency_count = df_analysis["inconsistency_flag"].sum()
    inconsistency_rate = (inconsistency_count / total) * 100 if total > 0 else 0.0

    web_sentiment = web_df["sentiment"].value_counts().to_dict() if not web_df.empty else {}
    survey_sentiment = survey_df["sentiment"].value_counts().to_dict() if not survey_df.empty else {}
    web_topics = web_df["topic"].value_counts().to_dict() if not web_df.empty else {}
    survey_topics = survey_df["topic"].value_counts().to_dict() if not survey_df.empty else {}

    # NPS: basado en el rating de encuestas interpretado como NPS (0-10)
    nps_val = None
    survey_feedback = df_feedback[df_feedback["source_type"] == "SURVEY"]
    if not survey_feedback.empty:
        nps_ratings = survey_feedback["rating"].dropna()
        if not nps_ratings.empty:
            promoters = (nps_ratings >= 9).sum()
            detractors = (nps_ratings <= 6).sum()
            total_nps = len(nps_ratings)
            nps_val = ((promoters / total_nps) - (detractors / total_nps)) * 100

    # CSAT: % de respuestas >= 4 (sobre ratings de web, escala 1-5)
    csat_val = None
    web_feedback = df_feedback[df_feedback["source_type"] == "WEB"]
    if not web_feedback.empty:
        web_ratings = web_feedback["rating"].dropna()
        if not web_ratings.empty:
            satisfied = (web_ratings >= 4).sum()
            csat_val = (satisfied / len(web_ratings)) * 100

    # CES: promedio aritmético escala 1-5 (todos los registros con rating)
    ces_val = None
    all_ratings = df_feedback["rating"].dropna()
    if not all_ratings.empty:
        ces_val = all_ratings.mean()

    # Satisfacción de Llegada: no calculable directamente desde la DB unificada
    # Se calculará desde los datos originales de encuestas si están disponibles
    sat_llegada = None

    return {
        "total_registros": total,
        "registros_web": len(web_df),
        "registros_survey": len(survey_df),
        "sentiment_distribution": sentiment_dist,
        "topic_distribution": topic_dist,
        "inconsistency_rate": round(inconsistency_rate, 2),
        "nps": round(nps_val, 2) if nps_val is not None else None,
        "csat": round(csat_val, 2) if csat_val is not None else None,
        "ces": round(ces_val, 2) if ces_val is not None else None,
        "sat_llegada": sat_llegada,
        "web_sentiment": web_sentiment,
        "survey_sentiment": survey_sentiment,
        "web_topics": web_topics,
        "survey_topics": survey_topics,
    }


def compute_sat_llegada(survey_csv_path: str) -> float | None:
    try:
        df = pd.read_csv(survey_csv_path)
        if "Llegada" in df.columns:
            llegada = df["Llegada"].dropna()
            if not llegada.empty:
                satisfied = (llegada >= 4).sum()
                return round((satisfied / len(llegada)) * 100, 2)
    except Exception:
        pass
    return None


def compute_nps_from_csv(survey_csv_path: str) -> float | None:
    try:
        df = pd.read_csv(survey_csv_path)
        if "NPS" in df.columns:
            nps_scores = df["NPS"].dropna()
            if not nps_scores.empty:
                promoters = (nps_scores >= 9).sum()
                detractors = (nps_scores <= 6).sum()
                total = len(nps_scores)
                return round(((promoters / total) - (detractors / total)) * 100, 2)
    except Exception:
        pass
    return None


def compute_csat_from_csv(survey_csv_path: str) -> float | None:
    try:
        df = pd.read_csv(survey_csv_path)
        if "CSAT" in df.columns:
            csat_scores = df["CSAT"].dropna()
            if not csat_scores.empty:
                satisfied = (csat_scores >= 4).sum()
                return round((satisfied / len(csat_scores)) * 100, 2)
    except Exception:
        pass
    return None


def get_gap_analysis() -> dict:
    df = db.get_analysis_dataframe()
    if df.empty:
        return {}

    web = df[df["source_type"] == "WEB"]
    survey = df[df["source_type"] == "SURVEY"]

    gaps = {}

    for topic in ["Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"]:
        web_topic = web[web["topic"] == topic]
        survey_topic = survey[survey["topic"] == topic]

        web_neg_pct = 0
        survey_neg_pct = 0

        if not web_topic.empty:
            web_neg_pct = (web_topic["sentiment"] == "Negativo").sum() / len(web_topic) * 100
        if not survey_topic.empty:
            survey_neg_pct = (survey_topic["sentiment"] == "Negativo").sum() / len(survey_topic) * 100

        gaps[topic] = {
            "web_negative_pct": round(web_neg_pct, 1),
            "survey_negative_pct": round(survey_neg_pct, 1),
            "gap": round(web_neg_pct - survey_neg_pct, 1),
            "web_count": len(web_topic),
            "survey_count": len(survey_topic),
        }

    return gaps
