import pandas as pd
import numpy as np
from database import get_all_feedback_with_analysis

np.random.seed(42)


def load_dataframe(conn) -> pd.DataFrame:
    rows = get_all_feedback_with_analysis(conn)
    if not rows:
        return pd.DataFrame()
    data = [dict(r) for r in rows]
    df = pd.DataFrame(data)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values("date").reset_index(drop=True)
    return df


def calc_arrival_satisfaction(df: pd.DataFrame) -> float:
    survey_df = df[df["source_type"] == "SURVEY"].copy()
    if survey_df.empty:
        return 0.0
    arrival_ratings = pd.read_csv("data/internal_surveys_sample.csv")
    if "Llegada" not in arrival_ratings.columns:
        return 0.0
    total = len(arrival_ratings)
    if total == 0:
        return 0.0
    favorable = (arrival_ratings["Llegada"] >= 4).sum()
    return round(float(favorable / total * 100), 2)


def calc_nps(df: pd.DataFrame) -> float:
    survey_df = df[df["source_type"] == "SURVEY"].copy()
    if survey_df.empty:
        return 0.0
    surveys = pd.read_csv("data/internal_surveys_sample.csv")
    if "NPS" not in surveys.columns:
        return 0.0
    total = len(surveys)
    if total == 0:
        return 0.0
    promoters = (surveys["NPS"] >= 9).sum()
    detractors = (surveys["NPS"] <= 6).sum()
    return round(float((promoters - detractors) / total * 100), 2)


def calc_csat(df: pd.DataFrame) -> float:
    survey_df = df[df["source_type"] == "SURVEY"].copy()
    if survey_df.empty:
        return 0.0
    surveys = pd.read_csv("data/internal_surveys_sample.csv")
    if "CSAT" not in surveys.columns:
        return 0.0
    total = len(surveys)
    if total == 0:
        return 0.0
    satisfied = (surveys["CSAT"] >= 4).sum()
    return round(float(satisfied / total * 100), 2)


def calc_ces(df: pd.DataFrame) -> float:
    all_ratings = df["rating"].dropna()
    if all_ratings.empty:
        return 0.0
    return round(float(all_ratings.mean()), 2)


def calc_inconsistency_rate(df: pd.DataFrame) -> float:
    processed = df[df["status"].notna()]
    if processed.empty:
        return 0.0
    total = len(processed)
    inconsistencies = (processed["inconsistency_flag"] == 1).sum()
    return round(float(inconsistencies / total * 100), 2)


def get_all_kpis(conn) -> dict:
    df = load_dataframe(conn)
    if df.empty:
        return {
            "satisfaccion_llegada": 0.0,
            "nps": 0.0,
            "csat": 0.0,
            "ces": 0.0,
            "tasa_inconsistencias": 0.0,
        }
    return {
        "satisfaccion_llegada": calc_arrival_satisfaction(df),
        "nps": calc_nps(df),
        "csat": calc_csat(df),
        "ces": calc_ces(df),
        "tasa_inconsistencias": calc_inconsistency_rate(df),
    }


def get_sentiment_distribution(conn) -> pd.DataFrame:
    df = load_dataframe(conn)
    if df.empty or "sentiment" not in df.columns:
        return pd.DataFrame()
    processed = df[df["sentiment"].notna()]
    return processed.groupby(["source_type", "sentiment"]).size().reset_index(name="count")


def get_topic_distribution(conn) -> pd.DataFrame:
    df = load_dataframe(conn)
    if df.empty or "topic" not in df.columns:
        return pd.DataFrame()
    processed = df[df["topic"].notna()]
    return processed.groupby(["source_type", "topic"]).size().reset_index(name="count")


def get_temporal_evolution(conn) -> pd.DataFrame:
    df = load_dataframe(conn)
    if df.empty or "date" not in df.columns:
        return pd.DataFrame()
    processed = df[df["sentiment"].notna()].copy()
    if processed.empty:
        return pd.DataFrame()
    processed["month"] = processed["date"].dt.to_period("M").astype(str)
    return processed.groupby(["month", "source_type"]).size().reset_index(name="count")


def get_gap_analysis(conn) -> pd.DataFrame:
    df = load_dataframe(conn)
    if df.empty or "sentiment" not in df.columns:
        return pd.DataFrame()
    processed = df[df["sentiment"].notna()]
    if processed.empty:
        return pd.DataFrame()

    web = processed[processed["source_type"] == "WEB"]
    survey = processed[processed["source_type"] == "SURVEY"]

    def sentiment_pcts(sub_df):
        total = len(sub_df)
        if total == 0:
            return {"Positivo": 0, "Neutral": 0, "Negativo": 0}
        return {
            "Positivo": round(float((sub_df["sentiment"] == "Positivo").sum() / total * 100), 1),
            "Neutral": round(float((sub_df["sentiment"] == "Neutral").sum() / total * 100), 1),
            "Negativo": round(float((sub_df["sentiment"] == "Negativo").sum() / total * 100), 1),
        }

    web_pcts = sentiment_pcts(web)
    survey_pcts = sentiment_pcts(survey)

    gap_data = []
    for sent in ["Positivo", "Neutral", "Negativo"]:
        gap_data.append({
            "Sentimiento": sent,
            "Web (%)": web_pcts[sent],
            "Encuestas (%)": survey_pcts[sent],
            "Brecha (pp)": round(web_pcts[sent] - survey_pcts[sent], 1),
        })

    return pd.DataFrame(gap_data)


def get_topic_gap_analysis(conn) -> pd.DataFrame:
    df = load_dataframe(conn)
    if df.empty or "topic" not in df.columns:
        return pd.DataFrame()
    processed = df[df["topic"].notna()]
    if processed.empty:
        return pd.DataFrame()

    web = processed[processed["source_type"] == "WEB"]
    survey = processed[processed["source_type"] == "SURVEY"]

    topics = sorted(processed["topic"].unique())
    gap_data = []
    for topic in topics:
        web_count = (web["topic"] == topic).sum()
        survey_count = (survey["topic"] == topic).sum()
        web_pct = round(float(web_count / len(web) * 100), 1) if len(web) > 0 else 0
        survey_pct = round(float(survey_count / len(survey) * 100), 1) if len(survey) > 0 else 0
        gap_data.append({
            "Tópico": topic,
            "Web (%)": web_pct,
            "Encuestas (%)": survey_pct,
            "Brecha (pp)": round(web_pct - survey_pct, 1),
        })

    return pd.DataFrame(gap_data)
