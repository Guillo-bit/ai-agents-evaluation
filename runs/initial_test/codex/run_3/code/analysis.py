from __future__ import annotations

import re

import pandas as pd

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
NEGATIVE_WORDS = [
    "bad",
    "terrible",
    "dirty",
    "slow",
    "rude",
    "poor",
    "awful",
    "worst",
]

TOPIC_KEYWORDS = {
    "room_comfort": ["room", "bed", "comfort"],
    "staff": ["staff", "service", "reception"],
    "cleanliness": ["clean", "dirty"],
    "food_beverage": ["food", "breakfast", "restaurant"],
    "checkin_checkout": ["check-in", "checkin", "checkout", "wait"],
    "value_price": ["price", "value"],
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:-[a-z]+)?", text.lower())


def _sentiment_counts(text: str) -> tuple[int, int]:
    tokens = _tokenize(text)
    positive_count = sum(1 for token in tokens if token in POSITIVE_WORDS)
    negative_count = sum(1 for token in tokens if token in NEGATIVE_WORDS)
    return positive_count, negative_count


def classify_sentiment(review_text: str) -> str:
    positive_count, negative_count = _sentiment_counts(review_text.lower())
    if positive_count > negative_count:
        return "positive"
    if negative_count > positive_count:
        return "negative"
    return "neutral"


def assign_topic(review_text: str) -> str:
    text = review_text.lower()
    for topic, keywords in TOPIC_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text:
                return topic
    return "other"


def mark_inconsistency(rating: float | int | None, sentiment: str) -> bool:
    if pd.isna(rating):
        return False
    if rating >= 4 and sentiment == "negative":
        return True
    if rating <= 2 and sentiment == "positive":
        return True
    return False


def analyze_reviews(reviews_df: pd.DataFrame) -> pd.DataFrame:
    output = reviews_df.copy()

    if "review_text" not in output.columns:
        output["review_text"] = pd.NA
    if "rating" not in output.columns:
        output["rating"] = pd.NA

    output["review_text"] = output["review_text"].fillna("").astype(str)
    output["sentiment"] = output["review_text"].apply(classify_sentiment)
    output["topic"] = output["review_text"].apply(assign_topic)
    output["is_inconsistent"] = output.apply(
        lambda row: mark_inconsistency(row["rating"], row["sentiment"]), axis=1
    )

    return output
