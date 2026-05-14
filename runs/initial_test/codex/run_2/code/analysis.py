"""Deterministic text analysis for hotel reviews."""

from __future__ import annotations

import re

import pandas as pd

POSITIVE_WORDS = ["good", "excellent", "amazing", "clean", "friendly", "great", "perfect", "nice"]
NEGATIVE_WORDS = ["bad", "terrible", "dirty", "slow", "rude", "poor", "awful", "worst"]

TOPIC_RULES = [
    ("room_comfort", ["room", "bed", "comfort"]),
    ("staff", ["staff", "service", "reception"]),
    ("cleanliness", ["clean", "dirty"]),
    ("food_beverage", ["food", "breakfast", "restaurant"]),
    ("checkin_checkout", ["check-in", "checkin", "checkout", "wait"]),
    ("value_price", ["price", "value"]),
]


def _count_occurrences(text: str, target_words: list[str]) -> int:
    words = re.findall(r"[a-zA-Z\-]+", text.lower())
    return sum(words.count(word) for word in target_words)


def classify_sentiment(review_text: str) -> str:
    text = str(review_text or "").lower()
    positive_count = _count_occurrences(text, POSITIVE_WORDS)
    negative_count = _count_occurrences(text, NEGATIVE_WORDS)

    if positive_count > negative_count:
        return "positive"
    if negative_count > positive_count:
        return "negative"
    return "neutral"


def assign_topic(review_text: str) -> str:
    text = str(review_text or "").lower()
    for topic, keywords in TOPIC_RULES:
        if any(keyword in text for keyword in keywords):
            return topic
    return "other"


def analyze_reviews(reviews_df: pd.DataFrame) -> pd.DataFrame:
    analyzed = reviews_df.copy()
    if analyzed.empty:
        analyzed["sentiment"] = []
        analyzed["topic"] = []
        analyzed["is_inconsistent"] = []
        return analyzed

    analyzed["sentiment"] = analyzed["review_text"].apply(classify_sentiment)
    analyzed["topic"] = analyzed["review_text"].apply(assign_topic)

    rating_numeric = pd.to_numeric(analyzed["rating"], errors="coerce")
    inconsistency_mask = ((rating_numeric >= 4) & (analyzed["sentiment"] == "negative")) | (
        (rating_numeric <= 2) & (analyzed["sentiment"] == "positive")
    )
    analyzed["is_inconsistent"] = inconsistency_mask.fillna(False)
    return analyzed
