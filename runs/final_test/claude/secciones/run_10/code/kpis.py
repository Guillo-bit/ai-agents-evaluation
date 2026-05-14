"""Cálculo de KPIs hoteleros exclusivamente con pandas."""

import pandas as pd
import database


def get_dataframe() -> pd.DataFrame:
    rows = database.get_all_feedback_with_analysis()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def calc_nps(df: pd.DataFrame) -> float | None:
    """NPS = % Promotores (9-10) - % Detractores (0-6). Solo aplica a SURVEY con rating NPS."""
    survey = df[df["source_type"] == "SURVEY"].copy()
    if survey.empty:
        return None
    ratings = survey["rating"].dropna()
    if ratings.empty:
        return None
    total = len(ratings)
    promoters = (ratings >= 9).sum()
    detractors = (ratings <= 6).sum()
    return round((promoters / total - detractors / total) * 100, 1)


def calc_csat(df: pd.DataFrame) -> float | None:
    """CSAT = % de respuestas con CSAT >= 4. Usa rating para WEB (escala 1-5)."""
    ratings = df["rating"].dropna()
    if ratings.empty:
        return None
    satisfied = (ratings >= 4).sum()
    return round(satisfied / len(ratings) * 100, 1)


def calc_arrival_satisfaction(df: pd.DataFrame, arrival_col_data: pd.Series | None = None) -> float | None:
    """Sat. Llegada: (conteo >= 4) / total * 100. Requiere datos de llegada de encuestas."""
    if arrival_col_data is None or arrival_col_data.empty:
        return None
    valid = arrival_col_data.dropna()
    if valid.empty:
        return None
    satisfied = (valid >= 4).sum()
    return round(satisfied / len(valid) * 100, 1)


def calc_ces(df: pd.DataFrame) -> float | None:
    """CES: promedio aritmético de ratings escala 1-5."""
    web = df[df["source_type"] == "WEB"]
    ratings = web["rating"].dropna()
    if ratings.empty:
        return None
    return round(ratings.mean(), 2)


def calc_inconsistency_rate(df: pd.DataFrame) -> float | None:
    """Tasa de inconsistencias: total inconsistencias / total registros * 100."""
    processed = df[df["status"] == "SUCCESS"]
    if processed.empty:
        return None
    total = len(processed)
    inconsistencies = (processed["inconsistency_flag"] == 1).sum()
    return round(inconsistencies / total * 100, 1)


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    processed = df[df["status"] == "SUCCESS"]
    if processed.empty:
        return pd.DataFrame()
    return processed.groupby(["source_type", "sentiment"]).size().reset_index(name="count")


def topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    processed = df[df["status"] == "SUCCESS"]
    if processed.empty:
        return pd.DataFrame()
    return processed.groupby(["source_type", "topic"]).size().reset_index(name="count")


def sentiment_by_source(df: pd.DataFrame) -> dict:
    """Retorna distribución de sentimiento separada por fuente para gap analysis."""
    processed = df[df["status"] == "SUCCESS"]
    result = {}
    for st in ["WEB", "SURVEY"]:
        subset = processed[processed["source_type"] == st]
        if subset.empty:
            result[st] = {}
            continue
        counts = subset["sentiment"].value_counts()
        total = counts.sum()
        result[st] = {s: round(c / total * 100, 1) for s, c in counts.items()}
    return result


def topic_by_source(df: pd.DataFrame) -> dict:
    processed = df[df["status"] == "SUCCESS"]
    result = {}
    for st in ["WEB", "SURVEY"]:
        subset = processed[processed["source_type"] == st]
        if subset.empty:
            result[st] = {}
            continue
        counts = subset["topic"].value_counts()
        total = counts.sum()
        result[st] = {t: round(c / total * 100, 1) for t, c in counts.items()}
    return result


def temporal_volume(df: pd.DataFrame) -> pd.DataFrame:
    processed = df[df["status"] == "SUCCESS"].copy()
    if processed.empty:
        return pd.DataFrame()
    processed["month"] = processed["date"].dt.to_period("M").astype(str)
    return processed.groupby(["month", "source_type"]).size().reset_index(name="count")


def generate_insights(df: pd.DataFrame) -> list[str]:
    """Genera insights automáticos basados en la comparativa de fuentes."""
    insights = []
    sent = sentiment_by_source(df)

    web_pos = sent.get("WEB", {}).get("Positivo", 0)
    survey_pos = sent.get("SURVEY", {}).get("Positivo", 0)
    web_neg = sent.get("WEB", {}).get("Negativo", 0)
    survey_neg = sent.get("SURVEY", {}).get("Negativo", 0)

    if web_pos and survey_pos:
        diff = abs(web_pos - survey_pos)
        if diff > 10:
            higher = "reseñas web" if web_pos > survey_pos else "encuestas internas"
            insights.append(
                f"Existe una brecha de {diff:.1f}pp en sentimiento positivo: las {higher} "
                f"muestran mayor satisfacción."
            )

    if web_neg and survey_neg:
        diff = abs(web_neg - survey_neg)
        if diff > 10:
            higher = "reseñas web" if web_neg > survey_neg else "encuestas internas"
            insights.append(
                f"Las {higher} concentran {diff:.1f}pp más de sentimiento negativo."
            )

    topics = topic_by_source(df)
    for source_label, source_key in [("reseñas web", "WEB"), ("encuestas", "SURVEY")]:
        source_topics = topics.get(source_key, {})
        if source_topics:
            top = max(source_topics, key=source_topics.get)
            insights.append(
                f"El tópico dominante en {source_label} es '{top}' ({source_topics[top]:.1f}%)."
            )

    incon = calc_inconsistency_rate(df)
    if incon is not None and incon > 5:
        insights.append(
            f"La tasa de inconsistencias ({incon:.1f}%) sugiere discrepancias entre "
            f"calificaciones numéricas y el sentimiento expresado en los comentarios."
        )

    if not insights:
        insights.append("No se detectaron brechas significativas entre fuentes.")

    return insights
