"""Sentiment analysis and aspect extraction for EV reviews.

Sentiment is computed with NLTK's VADER, a lexicon/rule based analyzer that works
well on short, informal product/review text without needing training data.

Aspect extraction is keyword based: each review is scanned for aspect-related
keywords (battery, charging, price, ...) and the review's sentiment is attributed
to the aspects it mentions. This gives a simple aspect-based sentiment breakdown
(which features are most loved vs most criticized).
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from .preprocess import clean_text

# Aspect -> keywords that signal the review is talking about that aspect.
ASPECT_KEYWORDS: dict[str, list[str]] = {
    "Battery / Range": ["battery", "range", "mileage", "charge holds", "km", "kilometer", "anxiety"],
    "Charging": ["charging", "charger", "charge", "fast charge", "supercharger", "plug"],
    "Price / Value": ["price", "expensive", "cost", "value", "money", "worth", "cheap", "resale", "investment"],
    "Performance": ["performance", "acceleration", "torque", "pickup", "power", "speed", "handling", "motor"],
    "Comfort / Interior": ["interior", "comfort", "comfortable", "seat", "cabin", "space", "spacious", "touchscreen", "infotainment"],
    "Service / Support": ["service", "support", "customer", "staff", "repair", "parts", "warranty", "after sales"],
}

POSITIVE = "Positive"
NEGATIVE = "Negative"
NEUTRAL = "Neutral"


@lru_cache(maxsize=1)
def _analyzer():
    """Return a VADER SentimentIntensityAnalyzer, downloading its lexicon."""
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer

    try:
        nltk.data.find("sentiment/vader_lexicon")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)

    return SentimentIntensityAnalyzer()


def score_text(text: str) -> float:
    """Return the VADER compound sentiment score in [-1, 1]."""
    if not isinstance(text, str) or not text.strip():
        return 0.0
    return _analyzer().polarity_scores(text)["compound"]


def label_from_score(compound: float, pos_threshold: float = 0.05, neg_threshold: float = -0.05) -> str:
    if compound >= pos_threshold:
        return POSITIVE
    if compound <= neg_threshold:
        return NEGATIVE
    return NEUTRAL


def analyze_sentiment(text: str) -> tuple[float, str]:
    score = score_text(text)
    return score, label_from_score(score)


def extract_aspects(text: str) -> list[str]:
    """Return the list of aspects mentioned in the review."""
    cleaned = clean_text(text)
    found = []
    for aspect, keywords in ASPECT_KEYWORDS.items():
        if any(kw in cleaned for kw in keywords):
            found.append(aspect)
    return found


def add_sentiment_columns(df: pd.DataFrame, text_col: str = "review_text") -> pd.DataFrame:
    """Return a copy of df with sentiment_score, sentiment and aspects columns."""
    df = df.copy()
    df["sentiment_score"] = df[text_col].apply(score_text)
    df["sentiment"] = df["sentiment_score"].apply(label_from_score)
    df["aspects"] = df[text_col].apply(extract_aspects)
    return df


def aspect_sentiment_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Explode aspects and summarize sentiment counts per aspect.

    Returns a DataFrame indexed by aspect with Positive/Negative/Neutral counts,
    a total, and an average sentiment score.
    """
    if "aspects" not in df.columns:
        df = add_sentiment_columns(df)

    exploded = df.explode("aspects").dropna(subset=["aspects"])
    if exploded.empty:
        return pd.DataFrame(columns=[POSITIVE, NEGATIVE, NEUTRAL, "total", "avg_score"])

    counts = (
        exploded.groupby(["aspects", "sentiment"]).size().unstack(fill_value=0)
    )
    for col in (POSITIVE, NEGATIVE, NEUTRAL):
        if col not in counts.columns:
            counts[col] = 0

    counts["total"] = counts[[POSITIVE, NEGATIVE, NEUTRAL]].sum(axis=1)
    counts["avg_score"] = exploded.groupby("aspects")["sentiment_score"].mean()
    counts = counts.sort_values("total", ascending=False)
    return counts[[POSITIVE, NEGATIVE, NEUTRAL, "total", "avg_score"]]
