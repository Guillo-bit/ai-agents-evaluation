import os

import pandas as pd

import database


def load_data():
    """Load all feedback with analysis from the database and return a DataFrame."""
    rows = database.get_all_feedback_with_analysis()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([dict(row) for row in rows])
    return df


def calculate_arrival_satisfaction(df):
    """Calculate arrival satisfaction from the original survey CSV.

    Reads data/internal_surveys_sample.csv and computes:
        (count of Llegada >= 4) / total * 100

    Returns float rounded to 1 decimal, or 0.0 if file or column missing.
    """
    csv_path = os.path.join("data", "internal_surveys_sample.csv")
    if not os.path.isfile(csv_path):
        return 0.0
    try:
        survey_df = pd.read_csv(csv_path)
    except Exception:
        return 0.0

    llegada_col = None
    for col in survey_df.columns:
        if col.strip().lower() == "llegada":
            llegada_col = col
            break
    if llegada_col is None:
        return 0.0

    scores = pd.to_numeric(survey_df[llegada_col], errors="coerce").dropna()
    if scores.empty:
        return 0.0

    total = len(scores)
    satisfied = len(scores[scores >= 4])
    return round(satisfied / total * 100, 1)


def calculate_nps(df):
    """Calculate Net Promoter Score from the original survey CSV.

    Reads data/internal_surveys_sample.csv and computes:
        NPS = % Promoters (NPS >= 9) - % Detractors (NPS <= 6)

    Returns float rounded to 1 decimal, or 0.0 if file or column missing.
    """
    csv_path = os.path.join("data", "internal_surveys_sample.csv")
    if not os.path.isfile(csv_path):
        return 0.0
    try:
        survey_df = pd.read_csv(csv_path)
    except Exception:
        return 0.0

    # Look for an NPS column (case-insensitive)
    nps_col = None
    for col in survey_df.columns:
        if col.strip().upper() == "NPS":
            nps_col = col
            break
    if nps_col is None:
        return 0.0

    scores = pd.to_numeric(survey_df[nps_col], errors="coerce").dropna()
    if scores.empty:
        return 0.0

    total = len(scores)
    promoters = len(scores[scores >= 9])
    detractors = len(scores[scores <= 6])
    nps = (promoters / total - detractors / total) * 100
    return round(nps, 1)


def calculate_csat(df):
    """Calculate CSAT as % of SURVEY responses where rating >= 4.

    Returns float rounded to 1 decimal, or 0.0 if no data.
    """
    if df.empty or "source_type" not in df.columns or "rating" not in df.columns:
        return 0.0
    surveys = df[df["source_type"] == "SURVEY"]
    if surveys.empty:
        return 0.0
    ratings = pd.to_numeric(surveys["rating"], errors="coerce").dropna()
    if ratings.empty:
        return 0.0
    total = len(ratings)
    satisfied = len(ratings[ratings >= 4])
    return round(satisfied / total * 100, 1)


def calculate_ces(df):
    """Calculate Customer Effort Score as arithmetic mean of SURVEY ratings.

    Returns float rounded to 2 decimals, or 0.0 if no data.
    """
    if df.empty or "source_type" not in df.columns or "rating" not in df.columns:
        return 0.0
    surveys = df[df["source_type"] == "SURVEY"]
    if surveys.empty:
        return 0.0
    ratings = pd.to_numeric(surveys["rating"], errors="coerce").dropna()
    if ratings.empty:
        return 0.0
    return round(ratings.mean(), 2)


def calculate_inconsistency_rate(df):
    """Calculate inconsistency rate across ALL data (WEB and SURVEY).

    Formula: (rows with inconsistency_flag == 1) / total rows * 100

    Returns float rounded to 1 decimal, or 0.0 if no data.
    """
    if df.empty or "inconsistency_flag" not in df.columns:
        return 0.0
    total = len(df)
    if total == 0:
        return 0.0
    inconsistent = len(df[df["inconsistency_flag"] == 1])
    return round(inconsistent / total * 100, 1)


def get_sentiment_distribution(df, source_type=None):
    """Count records grouped by sentiment.

    Parameters
    ----------
    df : DataFrame
        Full feedback-with-analysis DataFrame.
    source_type : str or None
        If provided, filter to 'WEB' or 'SURVEY' before counting.

    Returns dict like {"Positivo": 10, "Neutral": 5, "Negativo": 8}.
    """
    if df.empty or "sentiment" not in df.columns:
        return {}
    data = df.copy()
    if source_type is not None and "source_type" in data.columns:
        data = data[data["source_type"] == source_type]
    if data.empty:
        return {}
    counts = data.groupby("sentiment").size()
    return counts.to_dict()


def get_topic_distribution(df, source_type=None):
    """Count records grouped by topic.

    Parameters
    ----------
    df : DataFrame
        Full feedback-with-analysis DataFrame.
    source_type : str or None
        If provided, filter to 'WEB' or 'SURVEY' before counting.

    Returns dict mapping topic names to counts.
    """
    if df.empty or "topic" not in df.columns:
        return {}
    data = df.copy()
    if source_type is not None and "source_type" in data.columns:
        data = data[data["source_type"] == source_type]
    if data.empty:
        return {}
    counts = data.groupby("topic").size()
    return counts.to_dict()


def get_temporal_evolution(df):
    """Group records by month and source_type, counting records per group.

    Returns a DataFrame with columns: month, source_type, count
    suitable for plotting.
    """
    if df.empty or "date" not in df.columns or "source_type" not in df.columns:
        return pd.DataFrame(columns=["month", "source_type", "count"])
    data = df.copy()
    data["date_parsed"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date_parsed"])
    if data.empty:
        return pd.DataFrame(columns=["month", "source_type", "count"])
    data["month"] = data["date_parsed"].dt.to_period("M").astype(str)
    result = (
        data.groupby(["month", "source_type"])
        .size()
        .reset_index(name="count")
    )
    return result


def get_gap_analysis(df):
    """Compare sentiment distributions between WEB and SURVEY sources.

    For each sentiment value, calculates the percentage within WEB and
    within SURVEY, then computes the gap (web_pct - survey_pct).

    Returns DataFrame with columns: sentiment, web_pct, survey_pct, gap.
    """
    if df.empty or "sentiment" not in df.columns or "source_type" not in df.columns:
        return pd.DataFrame(columns=["sentiment", "web_pct", "survey_pct", "gap"])

    web = df[df["source_type"] == "WEB"]
    survey = df[df["source_type"] == "SURVEY"]

    sentiments = ["Positivo", "Neutral", "Negativo"]
    rows = []

    web_total = len(web) if not web.empty else 0
    survey_total = len(survey) if not survey.empty else 0

    for s in sentiments:
        web_count = len(web[web["sentiment"] == s]) if web_total > 0 else 0
        survey_count = len(survey[survey["sentiment"] == s]) if survey_total > 0 else 0
        web_pct = round(web_count / web_total * 100, 1) if web_total > 0 else 0.0
        survey_pct = round(survey_count / survey_total * 100, 1) if survey_total > 0 else 0.0
        gap = round(web_pct - survey_pct, 1)
        rows.append({
            "sentiment": s,
            "web_pct": web_pct,
            "survey_pct": survey_pct,
            "gap": gap,
        })

    return pd.DataFrame(rows)


def get_all_kpis(df=None):
    """Compute and return all KPIs as a dictionary.

    If *df* is None, loads data from the database via load_data().
    """
    if df is None:
        df = load_data()
    return {
        "sat_llegada": calculate_arrival_satisfaction(df),
        "nps": calculate_nps(df),
        "csat": calculate_csat(df),
        "ces": calculate_ces(df),
        "inconsistency_rate": calculate_inconsistency_rate(df),
    }
