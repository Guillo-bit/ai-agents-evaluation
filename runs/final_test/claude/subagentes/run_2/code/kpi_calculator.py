import pandas as pd
from database import get_all_feedback_with_analysis, get_feedback_by_source_type


def _rows_to_df(rows):
    """Convert SQLite rows to a pandas DataFrame."""
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


def get_all_data_df():
    """Get all feedback with analysis as a DataFrame."""
    rows = get_all_feedback_with_analysis()
    return _rows_to_df(rows)


def get_web_data_df():
    """Get web feedback with analysis as a DataFrame."""
    rows = get_feedback_by_source_type("WEB")
    return _rows_to_df(rows)


def get_survey_data_df():
    """Get survey feedback with analysis as a DataFrame."""
    rows = get_feedback_by_source_type("SURVEY")
    return _rows_to_df(rows)


def calc_satisfaction_llegada(df):
    """Sat. Llegada: (count llegada_score >= 4) / total * 100. Only for SURVEY."""
    if df.empty or "llegada_score" not in df.columns:
        return 0.0
    valid = df[df["llegada_score"].notna()]
    if valid.empty:
        return 0.0
    return (valid[valid["llegada_score"] >= 4].shape[0] / valid.shape[0]) * 100


def calc_nps(df):
    """NPS: % Promoters (9-10) - % Detractors (0-6). Uses nps_score column."""
    if df.empty or "nps_score" not in df.columns:
        return 0.0
    valid = df[df["nps_score"].notna()]
    if valid.empty:
        return 0.0
    total = valid.shape[0]
    promoters = valid[valid["nps_score"] >= 9].shape[0]
    detractors = valid[valid["nps_score"] <= 6].shape[0]
    return ((promoters - detractors) / total) * 100


def calc_csat(df):
    """CSAT: % of responses with rating >= 4."""
    if df.empty or "rating" not in df.columns:
        return 0.0
    valid = df[df["rating"].notna()]
    if valid.empty:
        return 0.0
    return (valid[valid["rating"] >= 4].shape[0] / valid.shape[0]) * 100


def calc_ces(df):
    """CES: arithmetic mean of rating on scale 1-5."""
    if df.empty or "rating" not in df.columns:
        return 0.0
    valid = df[df["rating"].notna()]
    if valid.empty:
        return 0.0
    return valid["rating"].mean()


def calc_inconsistency_rate(df):
    """Inconsistency rate: (total inconsistencies / total records) * 100."""
    if df.empty or "inconsistency_flag" not in df.columns:
        return 0.0
    total = df.shape[0]
    if total == 0:
        return 0.0
    inconsistencies = df[df["inconsistency_flag"] == 1].shape[0]
    return (inconsistencies / total) * 100


def calc_sentiment_distribution(df):
    """Calculate sentiment distribution as percentages."""
    if df.empty or "sentiment" not in df.columns:
        return {"Positivo": 0, "Neutral": 0, "Negativo": 0}
    counts = df["sentiment"].value_counts()
    total = counts.sum()
    if total == 0:
        return {"Positivo": 0, "Neutral": 0, "Negativo": 0}
    result = {}
    for s in ["Positivo", "Neutral", "Negativo"]:
        result[s] = round((counts.get(s, 0) / total) * 100, 1)
    return result


def calc_topic_distribution(df):
    """Calculate topic distribution as percentages."""
    if df.empty or "topic" not in df.columns:
        return {}
    counts = df["topic"].value_counts()
    total = counts.sum()
    if total == 0:
        return {}
    return {topic: round((count / total) * 100, 1) for topic, count in counts.items()}


def calc_all_kpis():
    """Calculate all KPIs for web and survey data separately."""
    web_df = get_web_data_df()
    survey_df = get_survey_data_df()
    all_df = get_all_data_df()

    kpis = {
        "web": {
            "total": len(web_df),
            "csat": round(calc_csat(web_df), 1),
            "ces": round(calc_ces(web_df), 2),
            "inconsistency_rate": round(calc_inconsistency_rate(web_df), 1),
            "sentiment": calc_sentiment_distribution(web_df),
            "topics": calc_topic_distribution(web_df),
        },
        "survey": {
            "total": len(survey_df),
            "nps": round(calc_nps(survey_df), 1),
            "csat": round(calc_csat(survey_df), 1),
            "ces": round(calc_ces(survey_df), 2),
            "satisfaction_llegada": round(calc_satisfaction_llegada(survey_df), 1),
            "inconsistency_rate": round(calc_inconsistency_rate(survey_df), 1),
            "sentiment": calc_sentiment_distribution(survey_df),
            "topics": calc_topic_distribution(survey_df),
        },
        "general": {
            "total": len(all_df),
            "inconsistency_rate": round(calc_inconsistency_rate(all_df), 1),
            "sentiment": calc_sentiment_distribution(all_df),
            "topics": calc_topic_distribution(all_df),
        }
    }

    return kpis


def get_temporal_data():
    """Get data grouped by date for temporal evolution charts."""
    all_df = get_all_data_df()
    if all_df.empty:
        return pd.DataFrame()

    all_df["date"] = pd.to_datetime(all_df["date"])
    grouped = all_df.groupby([pd.Grouper(key="date", freq="W"), "source_type"]).size().reset_index(name="count")
    return grouped


def get_gap_analysis():
    """Compare web vs survey sentiment and topic distributions."""
    web_df = get_web_data_df()
    survey_df = get_survey_data_df()

    web_sent = calc_sentiment_distribution(web_df)
    survey_sent = calc_sentiment_distribution(survey_df)

    web_topics = calc_topic_distribution(web_df)
    survey_topics = calc_topic_distribution(survey_df)

    all_topics = set(list(web_topics.keys()) + list(survey_topics.keys()))

    gap_sentiment = {}
    for s in ["Positivo", "Neutral", "Negativo"]:
        gap_sentiment[s] = round(web_sent.get(s, 0) - survey_sent.get(s, 0), 1)

    gap_topics = {}
    for t in all_topics:
        gap_topics[t] = round(web_topics.get(t, 0) - survey_topics.get(t, 0), 1)

    return {
        "web_sentiment": web_sent,
        "survey_sentiment": survey_sent,
        "gap_sentiment": gap_sentiment,
        "web_topics": web_topics,
        "survey_topics": survey_topics,
        "gap_topics": gap_topics,
    }
