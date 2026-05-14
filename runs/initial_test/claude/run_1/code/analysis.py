"""Sentiment analysis, topic extraction and inconsistency detection."""

import pandas as pd

POSITIVE_WORDS = ["good", "excellent", "amazing", "clean", "friendly", "great", "perfect", "nice"]
NEGATIVE_WORDS = ["bad", "terrible", "dirty", "slow", "rude", "poor", "awful", "worst"]

TOPICS = {
    "room_comfort": ["room", "bed", "comfort"],
    "staff": ["staff", "service", "reception"],
    "cleanliness": ["clean", "dirty"],
    "food_beverage": ["food", "breakfast", "restaurant"],
    "checkin_checkout": ["check-in", "checkin", "checkout", "wait"],
    "value_price": ["price", "value"],
}


def _classify_sentiment(text: str) -> str:
    """Classify a single review text into positive/negative/neutral."""
    if not text:
        return "neutral"
    text_lower = text.lower()
    pos = sum(text_lower.count(w) for w in POSITIVE_WORDS)
    neg = sum(text_lower.count(w) for w in NEGATIVE_WORDS)
    if pos > neg:
        return "positive"
    elif neg > pos:
        return "negative"
    return "neutral"


def _assign_topic(text: str) -> str:
    """Assign the first matching topic to a review text."""
    if not text:
        return "other"
    text_lower = text.lower()
    for topic, keywords in TOPICS.items():
        for kw in keywords:
            if kw in text_lower:
                return topic
    return "other"


def _is_inconsistent(row: pd.Series) -> bool:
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


def analyze_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Run full analysis pipeline on reviews: sentiment, topics, inconsistencies."""
    df = df.copy()
    df["sentiment"] = df["review_text"].apply(lambda t: _classify_sentiment(t) if isinstance(t, str) else "neutral")
    df["topic"] = df["review_text"].apply(lambda t: _assign_topic(t) if isinstance(t, str) else "other")
    df["inconsistent"] = df.apply(_is_inconsistent, axis=1)
    return df
