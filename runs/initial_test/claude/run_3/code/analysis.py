"""Analysis module: sentiment, topics, inconsistencies, and insights."""
from __future__ import annotations

import pandas as pd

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


def analyze_sentiment(text: str) -> str:
    """Classify sentiment based on keyword counts."""
    if not isinstance(text, str) or not text.strip():
        return "neutral"
    text_lower = text.lower()
    pos = sum(text_lower.count(w) for w in POSITIVE_WORDS)
    neg = sum(text_lower.count(w) for w in NEGATIVE_WORDS)
    if pos > neg:
        return "positive"
    elif neg > pos:
        return "negative"
    return "neutral"


def assign_topic(text: str) -> str:
    """Assign the first matching topic."""
    if not isinstance(text, str) or not text.strip():
        return "other"
    text_lower = text.lower()
    for topic, keywords in TOPIC_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                return topic
    return "other"


def detect_inconsistency(row) -> bool:
    """Check if rating and sentiment are inconsistent."""
    rating = row.get("rating")
    sentiment = row.get("sentiment")
    if pd.isna(rating) or sentiment is None:
        return False
    if rating >= 4 and sentiment == "negative":
        return True
    if rating <= 2 and sentiment == "positive":
        return True
    return False


def process_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Run full analysis pipeline on reviews."""
    df = df.copy()
    if "review_text" in df.columns:
        df["sentiment"] = df["review_text"].apply(analyze_sentiment)
        df["topic"] = df["review_text"].apply(assign_topic)
    else:
        df["sentiment"] = "neutral"
        df["topic"] = "other"
    df["inconsistency"] = df.apply(detect_inconsistency, axis=1)
    return df


def generate_insights(reviews_df: pd.DataFrame, kpis: dict) -> list[str]:
    """Generate at least 4 data-driven insights."""
    insights = []

    if reviews_df is not None and len(reviews_df) > 0 and "sentiment" in reviews_df.columns:
        total = len(reviews_df)
        neg_count = (reviews_df["sentiment"] == "negative").sum()
        neg_pct = round(neg_count / total * 100, 1) if total > 0 else 0
        if neg_pct > 30:
            insights.append(f"High negative sentiment: {neg_pct}% of reviews are negative. Immediate attention required.")
        elif neg_pct > 15:
            insights.append(f"Moderate negative sentiment: {neg_pct}% of reviews are negative. Monitoring recommended.")
        else:
            insights.append(f"Low negative sentiment: only {neg_pct}% of reviews are negative. Good performance.")

        if "topic" in reviews_df.columns:
            topic_counts = reviews_df["topic"].value_counts()
            dominant = topic_counts.index[0] if len(topic_counts) > 0 else "N/A"
            insights.append(f"Dominant topic: '{dominant}' with {topic_counts.iloc[0]} mentions." if len(topic_counts) > 0 else "No dominant topic found.")

        if "inconsistency" in reviews_df.columns:
            incon_count = reviews_df["inconsistency"].sum()
            incon_pct = round(incon_count / total * 100, 1) if total > 0 else 0
            insights.append(f"Inconsistencies detected: {incon_count} reviews ({incon_pct}%) show misalignment between rating and sentiment.")

    else:
        insights.append("No review data available for sentiment analysis.")
        insights.append("No topic data available.")
        insights.append("No inconsistency data available.")

    nps = kpis.get("nps")
    if nps is not None:
        if nps >= 50:
            insights.append(f"NPS is {nps}: Excellent customer loyalty. Guests are highly likely to recommend.")
        elif nps >= 0:
            insights.append(f"NPS is {nps}: Moderate loyalty. There is room for improvement in guest experience.")
        else:
            insights.append(f"NPS is {nps}: Negative NPS indicates more detractors than promoters. Urgent action needed.")
    else:
        insights.append("NPS not available: no survey data provided.")

    return insights
