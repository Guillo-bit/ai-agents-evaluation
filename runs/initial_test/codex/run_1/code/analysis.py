"""Deterministic review analysis utilities."""

from __future__ import annotations

import re
from collections import OrderedDict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

POSITIVE_WORDS = [
    "good",
    "excellent",
    "amazing",
    "clean",
    "friendly",
    "great",
    "perfect",
    "nice",
]
NEGATIVE_WORDS = ["bad", "terrible", "dirty", "slow", "rude", "poor", "awful", "worst"]

TOPIC_KEYWORDS: OrderedDict[str, list[str]] = OrderedDict(
    [
        ("room_comfort", ["room", "bed", "comfort"]),
        ("staff", ["staff", "service", "reception"]),
        ("cleanliness", ["clean", "dirty"]),
        ("food_beverage", ["food", "breakfast", "restaurant"]),
        ("checkin_checkout", ["check-in", "checkin", "checkout", "wait"]),
        ("value_price", ["price", "value"]),
    ]
)

SENTIMENT_COLORS = {
    "positive": "#2ca25f",
    "neutral": "#f0ad4e",
    "negative": "#de2d26",
}


def _count_occurrences(text: str, words: list[str]) -> int:
    lowered = text.lower()
    total = 0
    for word in words:
        total += len(re.findall(rf"\b{re.escape(word)}\b", lowered))
    return total


def classify_sentiment(text: str | None) -> str:
    if not isinstance(text, str):
        return "neutral"

    positive_count = _count_occurrences(text, POSITIVE_WORDS)
    negative_count = _count_occurrences(text, NEGATIVE_WORDS)

    if positive_count > negative_count:
        return "positive"
    if negative_count > positive_count:
        return "negative"
    return "neutral"


def assign_topic(text: str | None) -> str:
    if not isinstance(text, str):
        return "other"

    lowered = text.lower()
    for topic, keywords in TOPIC_KEYWORDS.items():
        for keyword in keywords:
            if keyword in lowered:
                return topic
    return "other"


def analyze_reviews(reviews_df: pd.DataFrame) -> pd.DataFrame:
    df = reviews_df.copy()
    if "review_text" not in df.columns:
        df["review_text"] = pd.NA
    if "rating" not in df.columns:
        df["rating"] = pd.NA

    df["sentiment"] = df["review_text"].apply(classify_sentiment)
    df["topic"] = df["review_text"].apply(assign_topic)

    rating_numeric = pd.to_numeric(df["rating"], errors="coerce")
    df["is_inconsistent"] = (
        (rating_numeric >= 4) & (df["sentiment"] == "negative")
    ) | ((rating_numeric <= 2) & (df["sentiment"] == "positive"))

    return df


def build_sentiment_chart(analyzed_reviews: pd.DataFrame) -> go.Figure:
    if "sentiment" not in analyzed_reviews.columns:
        analyzed_reviews = analyzed_reviews.assign(sentiment=pd.Series(dtype="object"))

    order = ["positive", "neutral", "negative"]
    counts = (
        analyzed_reviews["sentiment"]
        .value_counts(dropna=False)
        .reindex(order, fill_value=0)
        .rename_axis("sentiment")
        .reset_index(name="count")
    )

    fig = px.bar(
        counts,
        x="sentiment",
        y="count",
        color="sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        title="Distribución de sentimiento",
    )
    fig.update_layout(showlegend=False, xaxis_title="Sentimiento", yaxis_title="Cantidad")
    return fig


def build_topic_chart(analyzed_reviews: pd.DataFrame) -> go.Figure:
    if "topic" not in analyzed_reviews.columns:
        analyzed_reviews = analyzed_reviews.assign(topic=pd.Series(dtype="object"))

    counts = (
        analyzed_reviews["topic"]
        .value_counts(dropna=False)
        .rename_axis("topic")
        .reset_index(name="count")
    )

    fig = px.bar(
        counts,
        x="topic",
        y="count",
        color="topic",
        color_discrete_sequence=[
            "#4e79a7",
            "#59a14f",
            "#f28e2b",
            "#e15759",
            "#76b7b2",
            "#edc948",
            "#b07aa1",
        ],
        title="Distribución de tópicos",
    )
    fig.update_layout(showlegend=False, xaxis_title="Tópico", yaxis_title="Cantidad")
    return fig


def generate_insights(analyzed_reviews: pd.DataFrame, kpi_results: dict[str, float | None]) -> list[str]:
    insights: list[str] = []

    if analyzed_reviews.empty or "sentiment" not in analyzed_reviews.columns:
        insights.append("No hay reseñas para calcular el porcentaje de negativas.")
    else:
        total = int(analyzed_reviews["sentiment"].notna().sum())
        negatives = int((analyzed_reviews["sentiment"] == "negative").sum())
        if total == 0:
            insights.append("No hay reseñas válidas para calcular el porcentaje de negativas.")
        else:
            pct_negative = round((negatives / total) * 100, 2)
            insights.append(f"El {pct_negative}% de las reseñas se clasificó como negativo.")

    if analyzed_reviews.empty or "topic" not in analyzed_reviews.columns:
        insights.append("No hay datos para identificar el tópico dominante.")
    else:
        topic_counts = analyzed_reviews["topic"].value_counts()
        if topic_counts.empty:
            insights.append("No hay datos para identificar el tópico dominante.")
        else:
            dominant_topic = str(topic_counts.index[0])
            dominant_count = int(topic_counts.iloc[0])
            insights.append(
                f"El tópico dominante es '{dominant_topic}' con {dominant_count} menciones."
            )

    if analyzed_reviews.empty or "is_inconsistent" not in analyzed_reviews.columns:
        insights.append("No hay datos para evaluar inconsistencias entre rating y sentimiento.")
    else:
        valid_ratings = pd.to_numeric(analyzed_reviews["rating"], errors="coerce").notna()
        base = int(valid_ratings.sum())
        inconsistent_count = int(analyzed_reviews["is_inconsistent"].sum())
        if base == 0:
            insights.append("No hay ratings válidos para calcular inconsistencias.")
        else:
            inconsistent_pct = round((inconsistent_count / base) * 100, 2)
            insights.append(
                f"Se detectaron {inconsistent_count} reseñas inconsistentes ({inconsistent_pct}% de ratings válidos)."
            )

    nps_value = kpi_results.get("NPS")
    if nps_value is None or pd.isna(nps_value):
        insights.append("No hay datos válidos para calcular NPS.")
    elif nps_value >= 50:
        insights.append(f"NPS fuerte ({nps_value}), la percepción general de recomendación es alta.")
    elif nps_value >= 0:
        insights.append(f"NPS moderado ({nps_value}), conviene reforzar puntos de fricción operativa.")
    else:
        insights.append(f"NPS crítico ({nps_value}), hay más detractores que promotores.")

    return insights[:4]
