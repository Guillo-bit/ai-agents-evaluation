"""Cálculo de KPIs hoteleros exclusivamente con pandas."""

import pandas as pd


def calc_arrival_satisfaction(df: pd.DataFrame) -> float | None:
    """Sat. Llegada: (conteo >= 4 en 'Llegada') / total * 100. Solo SURVEY."""
    survey = df[df["source_type"] == "SURVEY"]
    if survey.empty or "Llegada" not in survey.columns:
        return None
    total = len(survey.dropna(subset=["Llegada"]))
    if total == 0:
        return None
    high = len(survey[survey["Llegada"] >= 4])
    return round(high / total * 100, 1)


def calc_nps(df: pd.DataFrame) -> float | None:
    """NPS: % Promotores (9-10) - % Detractores (0-6). Solo SURVEY."""
    survey = df[df["source_type"] == "SURVEY"]
    if survey.empty or "NPS" not in survey.columns:
        return None
    valid = survey.dropna(subset=["NPS"])
    total = len(valid)
    if total == 0:
        return None
    promoters = len(valid[valid["NPS"] >= 9]) / total * 100
    detractors = len(valid[valid["NPS"] <= 6]) / total * 100
    return round(promoters - detractors, 1)


def calc_csat(df: pd.DataFrame) -> float | None:
    """CSAT: % de respuestas >= 4. Solo SURVEY."""
    survey = df[df["source_type"] == "SURVEY"]
    if survey.empty or "CSAT" not in survey.columns:
        return None
    valid = survey.dropna(subset=["CSAT"])
    total = len(valid)
    if total == 0:
        return None
    high = len(valid[valid["CSAT"] >= 4])
    return round(high / total * 100, 1)


def calc_ces(df: pd.DataFrame) -> float | None:
    """CES: promedio aritmético escala 1-5. Usa rating para WEB y CSAT para SURVEY."""
    ratings = pd.concat([
        df.loc[df["source_type"] == "WEB", "rating"],
        df.loc[df["source_type"] == "SURVEY", "CSAT"] if "CSAT" in df.columns else pd.Series(dtype=float),
    ])
    valid = ratings.dropna()
    if valid.empty:
        return None
    return round(valid.mean(), 2)


def calc_inconsistency_rate(df_analysis: pd.DataFrame) -> float:
    """Tasa de inconsistencias: (total inconsistencias / total registros) * 100."""
    if df_analysis.empty:
        return 0.0
    total = len(df_analysis)
    inconsistent = len(df_analysis[df_analysis["inconsistency_flag"] == 1])
    return round(inconsistent / total * 100, 1)


def calc_web_avg_rating(df: pd.DataFrame) -> float | None:
    """Promedio de calificación para reseñas web."""
    web = df[df["source_type"] == "WEB"]
    if web.empty:
        return None
    valid = web["rating"].dropna()
    if valid.empty:
        return None
    return round(valid.mean(), 2)


def sentiment_distribution(df_analysis: pd.DataFrame, source_type: str = None) -> pd.DataFrame:
    """Distribución de sentimientos, opcionalmente filtrada por source_type."""
    data = df_analysis if source_type is None else df_analysis[df_analysis["source_type"] == source_type]
    if data.empty:
        return pd.DataFrame(columns=["sentiment", "count", "percentage"])
    dist = data.groupby("sentiment").size().reset_index(name="count")
    dist["percentage"] = round(dist["count"] / dist["count"].sum() * 100, 1)
    return dist


def topic_distribution(df_analysis: pd.DataFrame, source_type: str = None) -> pd.DataFrame:
    """Distribución de tópicos, opcionalmente filtrada por source_type."""
    data = df_analysis if source_type is None else df_analysis[df_analysis["source_type"] == source_type]
    if data.empty:
        return pd.DataFrame(columns=["topic", "count", "percentage"])
    dist = data.groupby("topic").size().reset_index(name="count")
    dist["percentage"] = round(dist["count"] / dist["count"].sum() * 100, 1)
    return dist.sort_values("count", ascending=False)


def gap_analysis(df_analysis: pd.DataFrame) -> pd.DataFrame:
    """Comparativa de sentimiento entre WEB y SURVEY por tópico."""
    if df_analysis.empty:
        return pd.DataFrame()

    results = []
    for topic in df_analysis["topic"].dropna().unique():
        topic_data = df_analysis[df_analysis["topic"] == topic]
        for src in ["WEB", "SURVEY"]:
            src_data = topic_data[topic_data["source_type"] == src]
            total = len(src_data)
            if total == 0:
                continue
            pos = len(src_data[src_data["sentiment"] == "Positivo"]) / total * 100
            neg = len(src_data[src_data["sentiment"] == "Negativo"]) / total * 100
            results.append({
                "topic": topic,
                "source_type": src,
                "pct_positivo": round(pos, 1),
                "pct_negativo": round(neg, 1),
                "total": total,
            })
    return pd.DataFrame(results)


def temporal_volume(df_analysis: pd.DataFrame) -> pd.DataFrame:
    """Volumen de registros por mes y source_type."""
    if df_analysis.empty:
        return pd.DataFrame()
    data = df_analysis.copy()
    data["month"] = pd.to_datetime(data["date"]).dt.to_period("M").astype(str)
    return data.groupby(["month", "source_type"]).size().reset_index(name="count")
