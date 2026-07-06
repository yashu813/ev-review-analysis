"""Generate a realistic synthetic dataset of Electric Vehicle customer reviews.

The dataset mimics what you would scrape from sites like Amazon, CarDekho, or
Twitter: free-text reviews across multiple EV models, a star rating, the source,
and a date. Sentiment labels are *not* included on purpose -- deriving them is the
job of the analysis pipeline (see src/sentiment.py).

Run:
    python src/generate_dataset.py
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

RANDOM_SEED = 42

EV_MODELS = [
    "Tesla Model 3",
    "Tesla Model Y",
    "Tata Nexon EV",
    "Tata Tiago EV",
    "MG ZS EV",
    "Hyundai Kona Electric",
    "Nissan Leaf",
    "BYD Atto 3",
    "Mahindra XUV400",
    "Kia EV6",
]

SOURCES = ["Amazon", "CarDekho", "Twitter", "YouTube", "Google Reviews"]

# Aspect -> (positive phrases, negative phrases)
ASPECTS = {
    "battery/range": (
        [
            "the battery range is amazing and easily lasts my weekly commute",
            "real world range is better than advertised, very impressed",
            "battery holds up great even on long highway drives",
            "I get solid mileage on a single charge, no range anxiety at all",
        ],
        [
            "the range drops drastically in winter and it worries me",
            "real range is much lower than the claimed figures, disappointing",
            "battery drains too fast when using the AC",
            "range anxiety is real, I constantly worry about running out of charge",
        ],
    ),
    "charging": (
        [
            "fast charging is super convenient and quick",
            "charging at home overnight is effortless and cheap",
            "the charging network coverage has been reliable for me",
        ],
        [
            "charging takes forever and public chargers are always broken",
            "finding a working charging station is a nightmare",
            "slow charging speed is a big drawback for long trips",
        ],
    ),
    "price/value": (
        [
            "great value for money considering the low running cost",
            "the savings on fuel make it totally worth the price",
            "overall a fantastic value package for the features you get",
        ],
        [
            "way too expensive for what it offers, not worth the money",
            "the price is on the higher side and service costs add up",
            "resale value is poor which makes it a bad investment",
        ],
    ),
    "performance": (
        [
            "instant torque and acceleration make driving so much fun",
            "the pickup is smooth and the car feels powerful",
            "handling is excellent and the ride is silky smooth",
        ],
        [
            "acceleration feels sluggish compared to what I expected",
            "the motor whines at high speed which is annoying",
            "performance drops noticeably when the battery is low",
        ],
    ),
    "comfort/interior": (
        [
            "the interior is premium and super comfortable for long drives",
            "spacious cabin and a quiet, comfortable ride",
            "love the touchscreen and the seats are very comfy",
        ],
        [
            "the interior feels cheap and plasticky for the price",
            "back seat is cramped and uncomfortable on long trips",
            "the infotainment system is laggy and frustrating to use",
        ],
    ),
    "service/support": (
        [
            "the service experience was smooth and the staff was helpful",
            "after sales support has been prompt and reliable",
            "quick and hassle free service every time",
        ],
        [
            "after sales service is terrible and parts take weeks to arrive",
            "the service center is unhelpful and overcharges for repairs",
            "poor customer support, nobody responds to complaints",
        ],
    ),
}

NEUTRAL_TEMPLATES = [
    "It is an okay car overall, nothing special but does the job.",
    "Decent EV for city use, has its ups and downs.",
    "Average experience so far, still getting used to it.",
    "The car is fine, meets basic expectations but could be better.",
    "Mixed feelings about it, some good points and some bad ones.",
]

POSITIVE_OPENERS = ["Absolutely love this car!", "Really happy with my purchase.", "Best decision I made this year.", "Highly recommend it."]
NEGATIVE_OPENERS = ["Quite disappointed with this car.", "Would not recommend it.", "Regret buying this.", "Expected much more for the money."]


def _make_review(rng: random.Random) -> tuple[str, int]:
    """Return (review_text, star_rating)."""
    sentiment = rng.choices(["positive", "negative", "neutral"], weights=[0.5, 0.35, 0.15])[0]

    if sentiment == "neutral":
        text = rng.choice(NEUTRAL_TEMPLATES)
        rating = rng.choice([3, 3, 4, 2])
        return text, rating

    n_aspects = rng.choice([1, 2, 2, 3])
    aspects = rng.sample(list(ASPECTS.keys()), k=n_aspects)
    idx = 0 if sentiment == "positive" else 1
    parts = [rng.choice(ASPECTS[a][idx]) for a in aspects]

    if sentiment == "positive":
        opener = rng.choice(POSITIVE_OPENERS)
        rating = rng.choice([5, 5, 4])
    else:
        opener = rng.choice(NEGATIVE_OPENERS)
        rating = rng.choice([1, 2, 2])

    body = ". ".join(p.capitalize() for p in parts)
    text = f"{opener} {body}."
    return text, rating


def generate(n_rows: int = 800, out_path: str | Path = "data/ev_reviews.csv") -> pd.DataFrame:
    rng = random.Random(RANDOM_SEED)
    start = date(2023, 1, 1)

    rows = []
    for i in range(n_rows):
        text, rating = _make_review(rng)
        rows.append(
            {
                "review_id": i + 1,
                "model": rng.choice(EV_MODELS),
                "source": rng.choice(SOURCES),
                "review_date": (start + timedelta(days=rng.randint(0, 900))).isoformat(),
                "rating": rating,
                "review_text": text,
            }
        )

    df = pd.DataFrame(rows).sort_values("review_date").reset_index(drop=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    df = generate(out_path=root / "data" / "ev_reviews.csv")
    print(f"Generated {len(df)} reviews -> data/ev_reviews.csv")
    print(df.head(5).to_string(index=False))
