"""Analysis module: sentiment, topics, inconsistencies, and insights."""
from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------------------
# Fixed word lists
# ---------------------------------------------------------------------------
POSITIVE_WORDS = ["good", "excellent", "amazing", "clean", "friendly", "great", "perfect", "nice"]
NEGATIVE_WORDS = ["bad", "terrible", "dirty", "slow", "rude", "poor", "awful", "worst"]

TOPIC_KEYWORDS = {
    "room_comfort": ["room", "bed", "comfort"],
    "staff": ["staff", "service", "reception"],
    "cleanliness": ["clean", "dirty"],
    "food_beverage": ["food", "breakfast", "restaurant"],
    "checkin_checkout": ["check-in", "checkin", "checkout", "wait"],
    "value_price": ["price", "value"],
}


# ---------------------------------------------------------------------------
# Sentiment
# ---------------------------------------------------------------------------

def classify_sentiment(text: str) -> str:
    """Return 'positive', 'negative', or 'neutral' based on word counts."""
    if not isinstance(text, str):
        return "neutral"
    words = text.lower().split()
    pos = sum(w in POSITIVE_WORDS for w in words)
    neg = sum(w in NEGATIVE_WORDS for w in words)
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "neutral"


# ---------------------------------------------------------------------------
# Topics
# ---------------------------------------------------------------------------

def assign_topic(text: str) -> str:
    """Return the first matching topic, or 'other'."""
    if not isinstance(text, str):
        return "other"
    lower = text.lower()
    for topic, keywords in TOPIC_KEYWORDS.items():
        for kw in keywords:
            if kw in lower:
                return topic
    return "other"


# ---------------------------------------------------------------------------
# Inconsistencies
# ---------------------------------------------------------------------------

def flag_inconsistency(row: pd.Series) -> bool:
    """True when rating and sentiment contradict each other."""
    rating = row.get("rating")
    sentiment = row.get("sentiment")
    if pd.isna(rating) or sentiment is None:
        return False
    if rating >= 4 and sentiment == "negative":
        return True
    if rating <= 2 and sentiment == "positive":
        return True
    return False


# ---------------------------------------------------------------------------
# Run full analysis on reviews DataFrame
# ---------------------------------------------------------------------------

def analyse_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Add sentiment, topic, and inconsistency columns."""
    df = df.copy()
    if "review_text" in df.columns:
        df["sentiment"] = df["review_text"].apply(classify_sentiment)
        df["topic"] = df["review_text"].apply(assign_topic)
    else:
        df["sentiment"] = "neutral"
        df["topic"] = "other"
    df["inconsistency"] = df.apply(flag_inconsistency, axis=1)
    return df


# ---------------------------------------------------------------------------
# Insights generation
# ---------------------------------------------------------------------------

def generate_insights(reviews: pd.DataFrame, kpis: dict) -> list[str]:
    """Return at least 4 data-driven insight strings."""
    insights: list[str] = []

    if reviews.empty:
        return ["No hay datos de resenas disponibles para generar insights."]

    total = len(reviews)

    # 1 - % negative
    if "sentiment" in reviews.columns:
        neg_count = (reviews["sentiment"] == "negative").sum()
        neg_pct = round(neg_count / total * 100, 1)
        if neg_pct > 30:
            insights.append(f"Alerta: {neg_pct}% de las resenas son negativas ({neg_count}/{total}). Se recomienda investigar las causas principales.")
        else:
            insights.append(f"El {neg_pct}% de las resenas son negativas ({neg_count}/{total}).")

    # 2 - dominant topic
    if "topic" in reviews.columns:
        topic_counts = reviews["topic"].value_counts()
        if not topic_counts.empty:
            top_topic = topic_counts.index[0]
            top_count = topic_counts.iloc[0]
            insights.append(f"El topico mas mencionado es '{top_topic}' con {top_count} menciones ({round(top_count/total*100,1)}%).")

    # 3 - inconsistencies
    if "inconsistency" in reviews.columns:
        inc_count = reviews["inconsistency"].sum()
        if inc_count > 0:
            insights.append(f"Se detectaron {int(inc_count)} resenas inconsistentes (rating contradice el sentimiento). Revisar manualmente.")
        else:
            insights.append("No se detectaron inconsistencias entre rating y sentimiento.")

    # 4 - NPS
    nps = kpis.get("nps")
    if nps is not None:
        if nps >= 50:
            insights.append(f"NPS de {nps}: excelente. Los huespedes son altamente promotores.")
        elif nps >= 0:
            insights.append(f"NPS de {nps}: aceptable, pero hay margen de mejora.")
        else:
            insights.append(f"NPS de {nps}: negativo. Se requiere atencion urgente a la experiencia del huesped.")

    # Ensure at least 4
    while len(insights) < 4:
        insights.append("Insight adicional no disponible por falta de datos.")

    return insights
