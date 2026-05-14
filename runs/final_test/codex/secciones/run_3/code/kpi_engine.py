from __future__ import annotations

import numpy as np
import pandas as pd


def rows_to_dataframe(rows: list[dict] | list[object]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=[
                "id",
                "text",
                "rating",
                "date",
                "source_name",
                "source_type",
                "hash",
                "arrival_score",
                "nps_score",
                "csat_score",
                "ces_score",
                "sentiment",
                "topic",
                "confidence",
                "inconsistency_flag",
                "status",
            ]
        )
    return pd.DataFrame([dict(row) for row in rows])


def calculate_business_kpis(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {
            "sat_llegada": np.nan,
            "nps": np.nan,
            "csat": np.nan,
            "ces": np.nan,
            "inconsistencias": np.nan,
        }

    survey_df = df[df["source_type"] == "SURVEY"].copy()
    valid_analysis_df = df[df["status"] == "SUCCESS"].copy()

    sat_llegada = _percent_condition(survey_df["arrival_score"], threshold=4)
    nps = _calculate_nps(survey_df["nps_score"])
    csat = _percent_condition(survey_df["csat_score"], threshold=4)
    ces = survey_df["ces_score"].dropna().mean() if "ces_score" in survey_df else np.nan
    inconsistencias = (
        valid_analysis_df["inconsistency_flag"].fillna(0).sum() / len(valid_analysis_df) * 100
        if len(valid_analysis_df) > 0
        else np.nan
    )

    return {
        "sat_llegada": float(sat_llegada) if not pd.isna(sat_llegada) else np.nan,
        "nps": float(nps) if not pd.isna(nps) else np.nan,
        "csat": float(csat) if not pd.isna(csat) else np.nan,
        "ces": float(ces) if not pd.isna(ces) else np.nan,
        "inconsistencias": float(inconsistencias) if not pd.isna(inconsistencias) else np.nan,
    }


def comparative_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["KPI", "WEB", "SURVEY"])

    success_df = df[df["status"] == "SUCCESS"].copy()
    rows = []
    for source in ("WEB", "SURVEY"):
        subset = success_df[success_df["source_type"] == source].copy()
        total = len(subset)
        pos = (subset["sentiment"] == "Positivo").mean() * 100 if total else np.nan
        neg = (subset["sentiment"] == "Negativo").mean() * 100 if total else np.nan
        incons = subset["inconsistency_flag"].mean() * 100 if total else np.nan
        conf = subset["confidence"].mean() if total else np.nan
        top_topic = subset["topic"].mode().iloc[0] if total and subset["topic"].notna().any() else "N/A"
        rows.append(
            {
                "source": source,
                "Volumen": float(total),
                "Sentimiento Positivo %": pos,
                "Sentimiento Negativo %": neg,
                "Inconsistencias %": incons,
                "Confianza Promedio": conf,
                "Tópico Dominante": top_topic,
            }
        )

    web = pd.Series(rows[0], name="WEB")
    survey = pd.Series(rows[1], name="SURVEY")

    data = []
    for kpi in ("Volumen", "Sentimiento Positivo %", "Sentimiento Negativo %", "Inconsistencias %", "Confianza Promedio", "Tópico Dominante"):
        data.append({"KPI": kpi, "WEB": web[kpi], "SURVEY": survey[kpi]})
    return pd.DataFrame(data)


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    success_df = df[df["status"] == "SUCCESS"].copy()
    if success_df.empty:
        return pd.DataFrame(columns=["source_type", "sentiment", "conteo"])
    return (
        success_df.groupby(["source_type", "sentiment"], dropna=False)
        .size()
        .reset_index(name="conteo")
        .sort_values(["source_type", "sentiment"])
    )


def topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    success_df = df[df["status"] == "SUCCESS"].copy()
    if success_df.empty:
        return pd.DataFrame(columns=["source_type", "topic", "conteo"])
    return (
        success_df.groupby(["source_type", "topic"], dropna=False)
        .size()
        .reset_index(name="conteo")
        .sort_values(["source_type", "conteo"], ascending=[True, False])
    )


def temporal_volume(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["date", "source_type", "conteo"])
    base = df.copy()
    base["date"] = pd.to_datetime(base["date"], errors="coerce").dt.date
    base = base.dropna(subset=["date"])
    return (
        base.groupby(["date", "source_type"], dropna=False)
        .size()
        .reset_index(name="conteo")
        .sort_values("date")
    )


def gap_analysis(df: pd.DataFrame) -> pd.DataFrame:
    success_df = df[df["status"] == "SUCCESS"].copy()
    if success_df.empty:
        return pd.DataFrame(columns=["topic", "neg_web", "neg_survey", "gap"])

    web = success_df[success_df["source_type"] == "WEB"].copy()
    survey = success_df[success_df["source_type"] == "SURVEY"].copy()

    web_neg = (
        web.assign(is_negative=web["sentiment"] == "Negativo")
        .groupby("topic", dropna=False)["is_negative"]
        .mean()
        .mul(100)
        .rename("neg_web")
    )
    survey_neg = (
        survey.assign(is_negative=survey["sentiment"] == "Negativo")
        .groupby("topic", dropna=False)["is_negative"]
        .mean()
        .mul(100)
        .rename("neg_survey")
    )
    merged = pd.concat([web_neg, survey_neg], axis=1).fillna(0).reset_index()
    merged["gap"] = merged["neg_web"] - merged["neg_survey"]
    return merged.sort_values("gap", ascending=False)


def _percent_condition(series: pd.Series, threshold: float) -> float:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if valid.empty:
        return np.nan
    return (valid.ge(threshold).sum() / len(valid)) * 100


def _calculate_nps(series: pd.Series) -> float:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if valid.empty:
        return np.nan
    promoters = valid.ge(9).sum() / len(valid) * 100
    detractors = valid.le(6).sum() / len(valid) * 100
    return promoters - detractors
