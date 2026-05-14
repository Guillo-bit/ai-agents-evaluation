import pandas as pd
import numpy as np


def calc_arrival_satisfaction(llegada_series: pd.Series) -> float:
    if llegada_series.empty:
        return 0.0
    total = llegada_series.dropna().shape[0]
    if total == 0:
        return 0.0
    satisfied = (llegada_series.dropna() >= 4).sum()
    return float(satisfied / total * 100)


def calc_nps(nps_series: pd.Series) -> float:
    clean = nps_series.dropna()
    if clean.empty:
        return 0.0
    total = len(clean)
    promoters = (clean >= 9).sum()
    detractors = (clean <= 6).sum()
    return float((promoters - detractors) / total * 100)


def calc_csat(csat_series: pd.Series) -> float:
    clean = csat_series.dropna()
    if clean.empty:
        return 0.0
    total = len(clean)
    satisfied = (clean >= 4).sum()
    return float(satisfied / total * 100)


def calc_ces(ces_series: pd.Series) -> float:
    clean = ces_series.dropna()
    if clean.empty:
        return 0.0
    return float(clean.mean())


def calc_inconsistency_rate(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    total = len(df)
    inconsistent = (df["inconsistency_flag"] == 1).sum()
    return float(inconsistent / total * 100)


def calc_sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["sentiment", "count", "percentage"])
    grouped = df.groupby("sentiment").size().reset_index(name="count")
    total = grouped["count"].sum()
    grouped["percentage"] = (grouped["count"] / total * 100).round(2)
    return grouped


def calc_topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["topic", "count", "percentage"])
    grouped = df.groupby("topic").size().reset_index(name="count")
    total = grouped["count"].sum()
    grouped["percentage"] = (grouped["count"] / total * 100).round(2)
    return grouped


def calc_sentiment_by_source(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    grouped = df.groupby(["source_type", "sentiment"]).size().reset_index(name="count")
    pivoted = grouped.pivot_table(
        index="source_type", columns="sentiment", values="count", fill_value=0
    )
    return pivoted


def calc_topic_by_source(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    grouped = df.groupby(["source_type", "topic"]).size().reset_index(name="count")
    pivoted = grouped.pivot_table(
        index="source_type", columns="topic", values="count", fill_value=0
    )
    return pivoted


def calc_monthly_volume(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["month", "source_type", "count"])
    tmp = df.copy()
    tmp["date"] = pd.to_datetime(tmp["date"], errors="coerce")
    tmp["month"] = tmp["date"].dt.to_period("M").astype(str)
    grouped = tmp.groupby(["month", "source_type"]).size().reset_index(name="count")
    return grouped


def generate_gap_analysis(df: pd.DataFrame) -> dict:
    result = {
        "web_sentiment": {},
        "survey_sentiment": {},
        "web_topics": {},
        "survey_topics": {},
        "gaps": [],
    }

    if df.empty:
        return result

    web = df[df["source_type"] == "WEB"]
    survey = df[df["source_type"] == "SURVEY"]

    def pct_distribution(subset, column):
        if subset.empty:
            return {}
        counts = subset[column].value_counts()
        total = counts.sum()
        return (counts / total * 100).round(2).to_dict()

    result["web_sentiment"] = pct_distribution(web, "sentiment")
    result["survey_sentiment"] = pct_distribution(survey, "sentiment")
    result["web_topics"] = pct_distribution(web, "topic")
    result["survey_topics"] = pct_distribution(survey, "topic")

    all_sentiments = set(list(result["web_sentiment"].keys()) + list(result["survey_sentiment"].keys()))
    for sentiment in sorted(all_sentiments):
        web_pct = result["web_sentiment"].get(sentiment, 0.0)
        survey_pct = result["survey_sentiment"].get(sentiment, 0.0)
        diff = abs(web_pct - survey_pct)
        if diff >= 5.0:
            label = sentiment.lower()
            result["gaps"].append(
                f"La percepcion {label} web es {web_pct:.1f}% vs {survey_pct:.1f}% en encuestas internas (diferencia de {diff:.1f}pp)"
            )

    all_topics = set(list(result["web_topics"].keys()) + list(result["survey_topics"].keys()))
    for topic in sorted(all_topics):
        web_pct = result["web_topics"].get(topic, 0.0)
        survey_pct = result["survey_topics"].get(topic, 0.0)
        diff = abs(web_pct - survey_pct)
        if diff >= 5.0:
            result["gaps"].append(
                f"El topico '{topic}' representa {web_pct:.1f}% en web vs {survey_pct:.1f}% en encuestas (diferencia de {diff:.1f}pp)"
            )

    return result
