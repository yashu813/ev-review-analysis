"""Train a classic ML sentiment classifier on the EV reviews.

This complements the rule-based VADER analyzer with a trainable model:
TF-IDF features + Logistic Regression. VADER labels are used as the training
target (a common weak-supervision approach when you have no hand labels), and
the model is evaluated on a held-out split.

Run:
    python src/train_model.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .preprocess import preprocess
from .sentiment import add_sentiment_columns


def train(data_path: str | Path, model_out: str | Path | None = None) -> Pipeline:
    df = pd.read_csv(data_path)
    df = add_sentiment_columns(df)
    df["clean_text"] = df["review_text"].apply(preprocess)

    X = df["clean_text"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    print(classification_report(y_test, preds))

    if model_out is not None:
        joblib.dump(pipe, model_out)
        print(f"Saved model -> {model_out}")

    return pipe


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    train(root / "data" / "ev_reviews.csv", root / "data" / "sentiment_model.joblib")
