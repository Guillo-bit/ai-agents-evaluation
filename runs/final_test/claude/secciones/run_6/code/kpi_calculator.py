import pandas as pd
import database as db


def calculate_kpis(conn) -> dict:
    analysis_df = db.get_all_analysis(conn)
    feedback_df = db.get_all_feedback(conn)

    if analysis_df.empty:
        return {}

    web = analysis_df[analysis_df["source_type"] == "WEB"].copy()
    survey = analysis_df[analysis_df["source_type"] == "SURVEY"].copy()

    survey_feedback = feedback_df[feedback_df["source_type"] == "SURVEY"].copy()

    results = {
        "general": _general_kpis(analysis_df),
        "web": _web_kpis(web),
        "survey": _survey_kpis(survey, survey_feedback, conn),
        "sentiment_distribution": _sentiment_distribution(analysis_df),
        "topic_distribution": _topic_distribution(analysis_df),
        "sentiment_by_source": _sentiment_by_source(analysis_df),
        "topic_by_source": _topic_by_source(analysis_df),
        "temporal": _temporal_analysis(analysis_df),
        "inconsistencies": _inconsistency_stats(analysis_df),
    }
    return results


def _general_kpis(df: pd.DataFrame) -> dict:
    total = len(df)
    sentiment_counts = df["sentiment"].value_counts()
    return {
        "total_registros": total,
        "positivos": int(sentiment_counts.get("Positivo", 0)),
        "neutrales": int(sentiment_counts.get("Neutral", 0)),
        "negativos": int(sentiment_counts.get("Negativo", 0)),
        "confianza_promedio": round(float(df["confidence"].mean()), 2),
        "tasa_inconsistencias": round(
            float(df["inconsistency_flag"].sum()) / total * 100 if total > 0 else 0, 2
        ),
    }


def _web_kpis(df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    total = len(df)
    sentiment_counts = df["sentiment"].value_counts()
    avg_rating = round(float(df["rating"].mean()), 2) if "rating" in df.columns else 0
    return {
        "total": total,
        "calificacion_promedio": avg_rating,
        "positivos_pct": round(int(sentiment_counts.get("Positivo", 0)) / total * 100, 1),
        "negativos_pct": round(int(sentiment_counts.get("Negativo", 0)) / total * 100, 1),
        "neutrales_pct": round(int(sentiment_counts.get("Neutral", 0)) / total * 100, 1),
    }


def _survey_kpis(survey_analysis: pd.DataFrame, survey_feedback: pd.DataFrame, conn) -> dict:
    if survey_analysis.empty:
        return {}

    raw_surveys = _get_raw_survey_data(conn)
    if raw_surveys.empty:
        return {"total": len(survey_analysis)}

    total = len(raw_surveys)

    nps_value = 0.0
    if "NPS" in raw_surveys.columns:
        promoters = len(raw_surveys[raw_surveys["NPS"] >= 9])
        detractors = len(raw_surveys[raw_surveys["NPS"] <= 6])
        nps_value = round((promoters / total - detractors / total) * 100, 1) if total > 0 else 0

    csat_value = 0.0
    if "CSAT" in raw_surveys.columns:
        satisfied = len(raw_surveys[raw_surveys["CSAT"] >= 4])
        csat_value = round(satisfied / total * 100, 1) if total > 0 else 0

    llegada_value = 0.0
    if "Llegada" in raw_surveys.columns:
        good_arrival = len(raw_surveys[raw_surveys["Llegada"] >= 4])
        llegada_value = round(good_arrival / total * 100, 1) if total > 0 else 0

    ces_value = 0.0
    if "CSAT" in raw_surveys.columns:
        ces_value = round(float(raw_surveys["CSAT"].mean()), 2)

    return {
        "total": len(survey_analysis),
        "nps": nps_value,
        "csat": csat_value,
        "sat_llegada": llegada_value,
        "ces": ces_value,
    }


def _get_raw_survey_data(conn) -> pd.DataFrame:
    try:
        feedback_df = db.get_all_feedback(conn)
        survey_df = feedback_df[feedback_df["source_type"] == "SURVEY"].copy()
        if survey_df.empty:
            return pd.DataFrame()

        from data_generator import SURVEYS_PATH
        import os
        if os.path.exists(SURVEYS_PATH):
            raw = pd.read_csv(SURVEYS_PATH)
            return raw
    except Exception:
        pass
    return pd.DataFrame()


def _sentiment_distribution(df: pd.DataFrame) -> dict:
    counts = df["sentiment"].value_counts()
    return {
        "Positivo": int(counts.get("Positivo", 0)),
        "Neutral": int(counts.get("Neutral", 0)),
        "Negativo": int(counts.get("Negativo", 0)),
    }


def _topic_distribution(df: pd.DataFrame) -> dict:
    counts = df["topic"].value_counts()
    return counts.to_dict()


def _sentiment_by_source(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["source_type", "sentiment"]).size().reset_index(name="count")


def _topic_by_source(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["source_type", "topic"]).size().reset_index(name="count")


def _temporal_analysis(df: pd.DataFrame) -> pd.DataFrame:
    df_copy = df.copy()
    df_copy["month"] = pd.to_datetime(df_copy["date"]).dt.to_period("M").astype(str)
    return df_copy.groupby(["month", "sentiment"]).size().reset_index(name="count")


def _inconsistency_stats(df: pd.DataFrame) -> dict:
    total = len(df)
    inconsistent = int(df["inconsistency_flag"].sum())
    return {
        "total_inconsistencias": inconsistent,
        "tasa": round(inconsistent / total * 100, 2) if total > 0 else 0,
        "por_fuente": df.groupby("source_type")["inconsistency_flag"].sum().to_dict(),
    }
