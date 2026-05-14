"""Cálculo de KPIs hoteleros exclusivamente con pandas."""

import pandas as pd


def compute_kpis(df: pd.DataFrame) -> dict:
    """Calcula todos los KPIs a partir del DataFrame con análisis procesado."""
    results = {}

    web = df[df["source_type"] == "WEB"].copy()
    survey = df[df["source_type"] == "SURVEY"].copy()
    all_data = df.copy()

    results["total_registros"] = len(all_data)
    results["total_web"] = len(web)
    results["total_survey"] = len(survey)

    processed = all_data[all_data["sentiment"].notna()]
    results["total_procesados"] = len(processed)

    results["kpis_web"] = _compute_source_kpis(web)
    results["kpis_survey"] = _compute_source_kpis(survey)
    results["kpis_global"] = _compute_source_kpis(all_data)

    results["sentiment_web"] = _sentiment_distribution(web)
    results["sentiment_survey"] = _sentiment_distribution(survey)
    results["sentiment_global"] = _sentiment_distribution(all_data)

    results["topic_web"] = _topic_distribution(web)
    results["topic_survey"] = _topic_distribution(survey)
    results["topic_global"] = _topic_distribution(all_data)

    total_with_analysis = len(all_data[all_data["inconsistency_flag"].notna()])
    total_inconsistencies = int(all_data["inconsistency_flag"].sum()) if total_with_analysis > 0 else 0
    results["tasa_inconsistencias"] = (
        round(total_inconsistencies / total_with_analysis * 100, 2) if total_with_analysis > 0 else 0.0
    )
    results["total_inconsistencias"] = total_inconsistencies

    return results


def _compute_source_kpis(df: pd.DataFrame) -> dict:
    kpis = {}

    ratings = df["rating"].dropna()

    # Sat. Llegada: uses llegada_rating for surveys, rating for web
    llegada_vals = pd.Series(dtype=float)
    if "llegada_rating" in df.columns:
        survey_llegada = df.loc[df["source_type"] == "SURVEY", "llegada_rating"].dropna()
        web_ratings = df.loc[df["source_type"] == "WEB", "rating"].dropna()
        llegada_vals = pd.concat([survey_llegada, web_ratings])
    else:
        llegada_vals = ratings

    if len(llegada_vals) > 0:
        sat_llegada_count = (llegada_vals >= 4).sum()
        kpis["sat_llegada"] = round(sat_llegada_count / len(llegada_vals) * 100, 2)
    else:
        kpis["sat_llegada"] = 0.0

    # NPS: uses nps_rating (0-10 scale) from surveys only
    nps_vals = pd.Series(dtype=float)
    if "nps_rating" in df.columns:
        nps_vals = df.loc[df["source_type"] == "SURVEY", "nps_rating"].dropna()

    if len(nps_vals) > 0:
        promotores = (nps_vals >= 9).sum()
        detractores = (nps_vals <= 6).sum()
        total_nps = len(nps_vals)
        kpis["nps"] = round((promotores / total_nps - detractores / total_nps) * 100, 2)
    else:
        kpis["nps"] = None

    # CSAT: rating >= 4 out of total (1-5 scale for both sources)
    if len(ratings) > 0:
        csat_favorable = (ratings >= 4).sum()
        kpis["csat"] = round(csat_favorable / len(ratings) * 100, 2)
    else:
        kpis["csat"] = 0.0

    # CES: promedio aritmético de ratings (escala 1-5)
    if len(ratings) > 0:
        kpis["ces"] = round(ratings.mean(), 2)
    else:
        kpis["ces"] = 0.0

    return kpis


def _sentiment_distribution(df: pd.DataFrame) -> dict:
    if "sentiment" not in df.columns or df["sentiment"].isna().all():
        return {"Positivo": 0, "Neutral": 0, "Negativo": 0}
    counts = df["sentiment"].value_counts()
    return {
        "Positivo": int(counts.get("Positivo", 0)),
        "Neutral": int(counts.get("Neutral", 0)),
        "Negativo": int(counts.get("Negativo", 0)),
    }


def _topic_distribution(df: pd.DataFrame) -> dict:
    if "topic" not in df.columns or df["topic"].isna().all():
        return {}
    counts = df["topic"].value_counts()
    return {str(k): int(v) for k, v in counts.items()}


def compute_gap_analysis(df: pd.DataFrame) -> dict:
    """Compara resultados cualitativos entre WEB y SURVEY."""
    web = df[df["source_type"] == "WEB"]
    survey = df[df["source_type"] == "SURVEY"]

    gaps = {}

    sent_web = _sentiment_distribution(web)
    sent_survey = _sentiment_distribution(survey)

    total_web = max(sum(sent_web.values()), 1)
    total_survey = max(sum(sent_survey.values()), 1)

    for sent in ["Positivo", "Neutral", "Negativo"]:
        pct_web = round(sent_web[sent] / total_web * 100, 1)
        pct_survey = round(sent_survey[sent] / total_survey * 100, 1)
        gaps[f"sent_{sent.lower()}_web"] = pct_web
        gaps[f"sent_{sent.lower()}_survey"] = pct_survey
        gaps[f"sent_{sent.lower()}_gap"] = round(pct_web - pct_survey, 1)

    topic_web = _topic_distribution(web)
    topic_survey = _topic_distribution(survey)
    all_topics = sorted(set(list(topic_web.keys()) + list(topic_survey.keys())))

    topic_gaps = []
    for t in all_topics:
        w = topic_web.get(t, 0)
        s = topic_survey.get(t, 0)
        topic_gaps.append({"topic": t, "web": w, "survey": s, "diff": w - s})
    gaps["topic_gaps"] = topic_gaps

    neg_web = web[web["sentiment"] == "Negativo"]["topic"].value_counts().to_dict() if len(web) > 0 else {}
    neg_survey = survey[survey["sentiment"] == "Negativo"]["topic"].value_counts().to_dict() if len(survey) > 0 else {}
    gaps["neg_topics_web"] = neg_web
    gaps["neg_topics_survey"] = neg_survey

    return gaps
