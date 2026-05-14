import pandas as pd
from database import get_processed_feedback


def get_processed_dataframe():
    rows = get_processed_feedback()
    if not rows:
        return pd.DataFrame()
    data = [dict(row) for row in rows]
    df = pd.DataFrame(data)
    return df


def calc_satisfaction_llegada(df_surveys):
    if df_surveys.empty or "rating" not in df_surveys.columns:
        return 0.0
    total = len(df_surveys)
    satisfied = len(df_surveys[df_surveys["rating"] >= 4])
    return round((satisfied / total) * 100, 2) if total > 0 else 0.0


def calc_nps(df_surveys):
    if df_surveys.empty or "rating" not in df_surveys.columns:
        return 0.0
    total = len(df_surveys)
    if total == 0:
        return 0.0
    promoters = len(df_surveys[df_surveys["rating"] >= 9])
    detractors = len(df_surveys[df_surveys["rating"] <= 6])
    nps = ((promoters - detractors) / total) * 100
    return round(nps, 2)


def calc_csat(df):
    if df.empty or "rating" not in df.columns:
        return 0.0
    total = len(df)
    satisfied = len(df[df["rating"] >= 4])
    return round((satisfied / total) * 100, 2) if total > 0 else 0.0


def calc_ces(df):
    if df.empty or "rating" not in df.columns:
        return 0.0
    return round(df["rating"].mean(), 2)


def calc_inconsistency_rate(df):
    if df.empty or "inconsistency_flag" not in df.columns:
        return 0.0
    total = len(df)
    inconsistent = len(df[df["inconsistency_flag"] == 1])
    return round((inconsistent / total) * 100, 2) if total > 0 else 0.0


def get_all_kpis():
    df = get_processed_dataframe()
    if df.empty:
        return {}

    df_web = df[df["source_type"] == "WEB"].copy()
    df_survey = df[df["source_type"] == "SURVEY"].copy()

    kpis = {
        "general": {
            "total_registros": len(df),
            "registros_web": len(df_web),
            "registros_encuestas": len(df_survey),
            "tasa_inconsistencias": calc_inconsistency_rate(df),
        },
        "web": {
            "csat": calc_csat(df_web),
            "ces": calc_ces(df_web),
            "tasa_inconsistencias": calc_inconsistency_rate(df_web),
        },
        "survey": {
            "satisfaccion_llegada": calc_satisfaction_llegada(df_survey),
            "nps": calc_nps(df_survey),
            "csat": calc_csat(df_survey),
            "ces": calc_ces(df_survey),
            "tasa_inconsistencias": calc_inconsistency_rate(df_survey),
        },
    }
    return kpis


def get_sentiment_distribution(df=None):
    if df is None:
        df = get_processed_dataframe()
    if df.empty:
        return pd.DataFrame()
    return df.groupby(["source_type", "sentiment"]).size().reset_index(name="count")


def get_topic_distribution(df=None):
    if df is None:
        df = get_processed_dataframe()
    if df.empty:
        return pd.DataFrame()
    return df.groupby(["source_type", "topic"]).size().reset_index(name="count")


def get_temporal_volume(df=None):
    if df is None:
        df = get_processed_dataframe()
    if df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)
    return df.groupby(["month", "source_type"]).size().reset_index(name="count")


def get_gap_analysis(df=None):
    if df is None:
        df = get_processed_dataframe()
    if df.empty:
        return {}

    df_web = df[df["source_type"] == "WEB"]
    df_survey = df[df["source_type"] == "SURVEY"]

    gap = {}

    for topic in ["Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"]:
        web_topic = df_web[df_web["topic"] == topic]
        survey_topic = df_survey[df_survey["topic"] == topic]

        web_neg_pct = 0.0
        survey_neg_pct = 0.0

        if len(web_topic) > 0:
            web_neg_pct = round(len(web_topic[web_topic["sentiment"] == "Negativo"]) / len(web_topic) * 100, 2)
        if len(survey_topic) > 0:
            survey_neg_pct = round(len(survey_topic[survey_topic["sentiment"] == "Negativo"]) / len(survey_topic) * 100, 2)

        gap[topic] = {
            "web_count": len(web_topic),
            "survey_count": len(survey_topic),
            "web_negative_pct": web_neg_pct,
            "survey_negative_pct": survey_neg_pct,
            "gap": round(web_neg_pct - survey_neg_pct, 2),
        }

    return gap
