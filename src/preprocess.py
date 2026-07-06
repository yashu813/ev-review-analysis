"""Text preprocessing utilities for EV review analysis.

Cleans raw review text so it can be fed into sentiment analysis, word clouds,
and topic extraction. Uses NLTK for stopwords and lemmatization with a graceful
fallback if the NLTK data is unavailable.
"""

from __future__ import annotations

import re
from functools import lru_cache

_URL_RE = re.compile(r"http\S+|www\.\S+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTISPACE_RE = re.compile(r"\s+")

# A small built-in stopword list used as a fallback when NLTK data is missing.
_FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
    "into", "is", "it", "its", "of", "on", "or", "such", "that", "the", "their",
    "then", "there", "these", "they", "this", "to", "was", "will", "with", "i",
    "me", "my", "we", "you", "your", "he", "she", "him", "her", "so", "very",
    "just", "too", "also", "am", "been", "being", "have", "has", "had", "do",
    "does", "did", "not", "no", "can", "could", "would", "should", "up", "out",
}


@lru_cache(maxsize=1)
def _nltk_tools():
    """Load NLTK stopwords + lemmatizer, downloading data if needed.

    Returns (stopwords_set, lemmatizer) or (None, None) on failure.
    """
    try:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        for pkg, path in [
            ("stopwords", "corpora/stopwords"),
            ("wordnet", "corpora/wordnet"),
            ("omw-1.4", "corpora/omw-1.4"),
        ]:
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(pkg, quiet=True)

        return set(stopwords.words("english")), WordNetLemmatizer()
    except Exception:
        return None, None


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/punctuation/numbers and collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _MULTISPACE_RE.sub(" ", text)
    return text.strip()


def tokenize(text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> list[str]:
    """Clean, split, optionally remove stopwords and lemmatize a review."""
    cleaned = clean_text(text)
    tokens = [t for t in cleaned.split() if len(t) > 2]

    stopwords_set, lemmatizer = _nltk_tools()
    stops = stopwords_set if stopwords_set is not None else _FALLBACK_STOPWORDS

    if remove_stopwords:
        tokens = [t for t in tokens if t not in stops]

    if lemmatize and lemmatizer is not None:
        tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return tokens


def preprocess(text: str) -> str:
    """Return the fully preprocessed review as a single space-joined string."""
    return " ".join(tokenize(text))
