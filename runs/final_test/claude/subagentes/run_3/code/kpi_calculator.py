import os

import pandas as pd

import database

SURVEY_CSV_PATH = "data/internal_surveys_sample.csv"


def _read_survey_csv() -> pd.DataFrame | None:
    if not os.path.exists(SURVEY_CSV_PATH):
        return None
    df = pd.read_csv(SURVEY_CSV_PATH)
    if df.empty:
        return None
    return df


def _safe_pct(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return round(numerator / denominator * 100, 2)


def calculate_kpis(df: pd.DataFrame) -> dict:
    df_web = df[df["source_type"] == "WEB"]
    df_survey = df[df["source_type"] == "SURVEY"]

    survey_csv = _read_survey_csv()

    if survey_csv is not None:
        n = len(survey_csv)
        sat_llegada = _safe_pct((survey_csv["Llegada"] >= 4).sum(), n)
        promoters_pct = (survey_csv["NPS"] >= 9).sum() / n * 100
        detractors_pct = (survey_csv["NPS"] <= 6).sum() / n * 100
        nps = round(promoters_pct - detractors_pct, 2)
        csat = _safe_pct((survey_csv["CSAT"] >= 4).sum(), n)
        ces = round(survey_csv["CSAT"].mean(), 2) if survey_csv["CSAT"].notna().any() else 0.0
    else:
        sat_llegada = 0.0
        n_survey = len(df_survey)
        if n_survey > 0:
            promoters_pct = (df_survey["rating"] >= 9).sum() / n_survey * 100
            detractors_pct = (df_survey["rating"] <= 6).sum() / n_survey * 100
            nps = round(promoters_pct - detractors_pct, 2)
        else:
            nps = 0.0
        csat = 0.0
        ces = 0.0

    total = len(df)
    inconsistency_rate = _safe_pct(
        (df["inconsistency_flag"] == 1).sum(), total
    ) if total > 0 else 0.0

    sentiment_grouped = df.groupby(["source_type", "sentiment"]).size()
    sentiment_counts = {
        src: group.droplevel(0).to_dict()
        for src, group in sentiment_grouped.groupby(level=0)
    }

    topic_grouped = df.groupby(["source_type", "topic"]).size()
    topic_counts = {
        src: group.droplevel(0).to_dict()
        for src, group in topic_grouped.groupby(level=0)
    }

    return {
        "sat_llegada": sat_llegada,
        "nps": nps,
        "csat": csat,
        "ces": ces,
        "inconsistency_rate": inconsistency_rate,
        "sentiment_counts": sentiment_counts,
        "topic_counts": topic_counts,
        "total_records": total,
        "total_processed": int(df["sentiment"].notna().sum()),
        "total_web": len(df_web),
        "total_survey": len(df_survey),
    }


def get_gap_analysis(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"sentiment_gap": {}, "topic_gap": {}}

    sentiment_pct = (
        df.groupby(["source_type", "sentiment"])
        .size()
        .groupby(level=0)
        .transform(lambda x: round(x / x.sum() * 100, 2))
    )
    sentiment_pivot = sentiment_pct.unstack(level=0).fillna(0.0)
    sentiment_gap = {}
    for sentiment_val in sentiment_pivot.index:
        row = sentiment_pivot.loc[sentiment_val]
        web_val = row.get("WEB", 0.0)
        survey_val = row.get("SURVEY", 0.0)
        sentiment_gap[sentiment_val] = {
            "WEB": float(web_val),
            "SURVEY": float(survey_val),
            "gap": round(float(web_val - survey_val), 2),
        }

    topic_pct = (
        df.groupby(["source_type", "topic"])
        .size()
        .groupby(level=0)
        .transform(lambda x: round(x / x.sum() * 100, 2))
    )
    topic_pivot = topic_pct.unstack(level=0).fillna(0.0)
    topic_gap = {}
    for topic_val in topic_pivot.index:
        row = topic_pivot.loc[topic_val]
        web_val = row.get("WEB", 0.0)
        survey_val = row.get("SURVEY", 0.0)
        topic_gap[topic_val] = {
            "WEB": float(web_val),
            "SURVEY": float(survey_val),
            "gap": round(float(web_val - survey_val), 2),
        }

    return {"sentiment_gap": sentiment_gap, "topic_gap": topic_gap}


def get_temporal_data(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["period", "source_type", "count"])

    tmp = df.copy()
    tmp["date"] = pd.to_datetime(tmp["date"], errors="coerce")
    tmp = tmp.dropna(subset=["date"])

    if tmp.empty:
        return pd.DataFrame(columns=["period", "source_type", "count"])

    tmp["period"] = tmp["date"].dt.to_period("M").astype(str)

    result = (
        tmp.groupby(["period", "source_type"])
        .size()
        .reset_index(name="count")
        .sort_values("period")
    )

    return result
