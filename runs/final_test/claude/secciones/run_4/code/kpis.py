"""Cálculo de KPIs hoteleros exclusivamente con pandas — SPEC §6."""

import pandas as pd
import database


def _load_dataframes() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = database.get_all_feedback_with_analysis()
    if not rows:
        return pd.DataFrame(), pd.DataFrame()

    df = pd.DataFrame(rows)
    df_web = df[df["source_type"] == "WEB"].copy()
    df_survey = df[df["source_type"] == "SURVEY"].copy()
    return df_web, df_survey


def load_full_dataframe() -> pd.DataFrame:
    rows = database.get_all_feedback_with_analysis()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def calc_satisfaction_llegada(df_survey: pd.DataFrame) -> float | None:
    """Sat. Llegada: (conteo >= 4 en 'rating') / total * 100 para encuestas."""
    if df_survey.empty or "rating" not in df_survey.columns:
        return None
    total = len(df_survey)
    if total == 0:
        return None
    satisfechos = df_survey[df_survey["rating"] >= 4].shape[0]
    return round((satisfechos / total) * 100, 1)


def calc_nps(df_survey: pd.DataFrame) -> float | None:
    """NPS: % Promotores (9-10) - % Detractores (0-6)."""
    if df_survey.empty or "rating" not in df_survey.columns:
        return None
    total = len(df_survey)
    if total == 0:
        return None
    promotores = df_survey[df_survey["rating"] >= 9].shape[0]
    detractores = df_survey[df_survey["rating"] <= 6].shape[0]
    return round((promotores / total - detractores / total) * 100, 1)


def calc_csat(df: pd.DataFrame) -> float | None:
    """CSAT: % de respuestas >= 4."""
    if df.empty or "rating" not in df.columns:
        return None
    total = len(df)
    if total == 0:
        return None
    satisfechos = df[df["rating"] >= 4].shape[0]
    return round((satisfechos / total) * 100, 1)


def calc_ces(df: pd.DataFrame) -> float | None:
    """CES: promedio aritmético escala 1-5."""
    if df.empty or "rating" not in df.columns:
        return None
    return round(df["rating"].mean(), 2)


def calc_inconsistency_rate(df: pd.DataFrame) -> float | None:
    """Tasa de inconsistencias: (total inconsistencias / total registros) * 100."""
    if df.empty or "inconsistency_flag" not in df.columns:
        return None
    total = len(df)
    if total == 0:
        return None
    inconsistencies = df[df["inconsistency_flag"] == 1].shape[0]
    return round((inconsistencies / total) * 100, 1)


def get_all_kpis() -> dict:
    df_web, df_survey = _load_dataframes()
    df_all = pd.concat([df_web, df_survey], ignore_index=True) if not df_web.empty or not df_survey.empty else pd.DataFrame()

    return {
        "nps": calc_nps(df_survey),
        "csat_web": calc_csat(df_web),
        "csat_survey": calc_csat(df_survey),
        "csat_global": calc_csat(df_all),
        "ces_web": calc_ces(df_web),
        "ces_survey": calc_ces(df_survey),
        "sat_llegada": calc_satisfaction_llegada(df_survey),
        "inconsistency_rate": calc_inconsistency_rate(df_all),
        "inconsistency_rate_web": calc_inconsistency_rate(df_web),
        "inconsistency_rate_survey": calc_inconsistency_rate(df_survey),
        "total_web": len(df_web),
        "total_survey": len(df_survey),
        "total": len(df_all),
    }


def get_sentiment_distribution(source_type: str | None = None) -> pd.DataFrame:
    df = load_full_dataframe()
    if df.empty:
        return pd.DataFrame()
    if source_type:
        df = df[df["source_type"] == source_type]
    if "sentiment" not in df.columns or df["sentiment"].isna().all():
        return pd.DataFrame()
    return df.groupby("sentiment").size().reset_index(name="count")


def get_topic_distribution(source_type: str | None = None) -> pd.DataFrame:
    df = load_full_dataframe()
    if df.empty:
        return pd.DataFrame()
    if source_type:
        df = df[df["source_type"] == source_type]
    if "topic" not in df.columns or df["topic"].isna().all():
        return pd.DataFrame()
    return df.groupby("topic").size().reset_index(name="count")


def get_temporal_volume() -> pd.DataFrame:
    df = load_full_dataframe()
    if df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)
    return df.groupby(["month", "source_type"]).size().reset_index(name="count")


def get_gap_analysis() -> pd.DataFrame:
    df = load_full_dataframe()
    if df.empty:
        return pd.DataFrame()
    if "sentiment" not in df.columns or df["sentiment"].isna().all():
        return pd.DataFrame()
    pivot = df.groupby(["source_type", "sentiment"]).size().unstack(fill_value=0)
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100
    return pivot_pct.round(1)
