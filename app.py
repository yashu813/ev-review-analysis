"""Streamlit web app for Electric Vehicle Review Analysis.

Run:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from wordcloud import WordCloud

from src.preprocess import preprocess
from src.sentiment import (
    NEGATIVE,
    NEUTRAL,
    POSITIVE,
    add_sentiment_columns,
    analyze_sentiment,
    aspect_sentiment_summary,
)

DATA_PATH = Path(__file__).resolve().parent / "data" / "ev_reviews.csv"

SENTIMENT_COLORS = {POSITIVE: "#2e7d32", NEGATIVE: "#c62828", NEUTRAL: "#f9a825"}

st.set_page_config(page_title="EV Review Analysis", page_icon="🔋", layout="wide")


@st.cache_data(show_spinner="Loading and analyzing reviews...")
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["review_date"])
    df = add_sentiment_columns(df)
    df["clean_text"] = df["review_text"].apply(preprocess)
    return df


def render_kpis(df: pd.DataFrame) -> None:
    total = len(df)
    pos = (df["sentiment"] == POSITIVE).mean() * 100
    neg = (df["sentiment"] == NEGATIVE).mean() * 100
    avg_rating = df["rating"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Reviews", f"{total:,}")
    c2.metric("Positive", f"{pos:.1f}%")
    c3.metric("Negative", f"{neg:.1f}%")
    c4.metric("Avg Rating", f"{avg_rating:.2f} / 5")


def sentiment_distribution_chart(df: pd.DataFrame) -> None:
    counts = df["sentiment"].value_counts().reindex([POSITIVE, NEUTRAL, NEGATIVE]).fillna(0)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(counts.index, counts.values, color=[SENTIMENT_COLORS[s] for s in counts.index])
    ax.set_ylabel("Number of reviews")
    ax.set_title("Overall Sentiment Distribution")
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(int(v)), ha="center", va="bottom")
    st.pyplot(fig)


def sentiment_by_model_chart(df: pd.DataFrame) -> None:
    pivot = (
        df.groupby(["model", "sentiment"]).size().unstack(fill_value=0)
        .reindex(columns=[POSITIVE, NEUTRAL, NEGATIVE], fill_value=0)
    )
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=True).index]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    pivot.plot(
        kind="barh", stacked=True, ax=ax,
        color=[SENTIMENT_COLORS[c] for c in pivot.columns],
    )
    ax.set_xlabel("Number of reviews")
    ax.set_ylabel("")
    ax.set_title("Sentiment by EV Model")
    ax.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")
    st.pyplot(fig)


def aspect_chart(summary: pd.DataFrame) -> None:
    if summary.empty:
        st.info("No aspects detected.")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    order = summary.sort_values("avg_score").index
    s = summary.loc[order]
    ax.barh(
        s.index, s["avg_score"],
        color=["#c62828" if v < 0 else "#2e7d32" for v in s["avg_score"]],
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Average sentiment score (-1 to +1)")
    ax.set_title("Aspect-Based Sentiment: what buyers love vs criticize")
    st.pyplot(fig)


def wordcloud_for(df: pd.DataFrame, sentiment: str) -> None:
    text = " ".join(df.loc[df["sentiment"] == sentiment, "clean_text"])
    if not text.strip():
        st.info(f"No {sentiment.lower()} reviews to show.")
        return
    wc = WordCloud(width=800, height=400, background_color="white", colormap="viridis").generate(text)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)


def trend_chart(df: pd.DataFrame) -> None:
    monthly = (
        df.set_index("review_date")
        .groupby([pd.Grouper(freq="ME"), "sentiment"]).size().unstack(fill_value=0)
        .reindex(columns=[POSITIVE, NEUTRAL, NEGATIVE], fill_value=0)
    )
    if monthly.empty:
        st.info("Not enough data for a trend.")
        return
    fig, ax = plt.subplots(figsize=(10, 3.5))
    monthly.plot(ax=ax, color=[SENTIMENT_COLORS[c] for c in monthly.columns], marker="o", ms=3)
    ax.set_xlabel("")
    ax.set_ylabel("Reviews")
    ax.set_title("Sentiment Trend Over Time (monthly)")
    ax.legend(title="Sentiment")
    st.pyplot(fig)


def main() -> None:
    st.title("🔋 Electric Vehicle Review Analysis")
    st.caption(
        "Turn thousands of unstructured EV customer reviews into structured "
        "insights: overall sentiment, what buyers love vs criticize, and trends."
    )

    if not DATA_PATH.exists():
        st.error(
            "Dataset not found. Generate it first:\n\n"
            "```\npython src/generate_dataset.py\n```"
        )
        st.stop()

    df = load_data(str(DATA_PATH))

    # ---- Sidebar filters ----
    st.sidebar.header("Filters")
    models = sorted(df["model"].unique())
    sources = sorted(df["source"].unique())
    sel_models = st.sidebar.multiselect("EV model", models, default=models)
    sel_sources = st.sidebar.multiselect("Source", sources, default=sources)
    sel_sentiments = st.sidebar.multiselect(
        "Sentiment", [POSITIVE, NEUTRAL, NEGATIVE], default=[POSITIVE, NEUTRAL, NEGATIVE]
    )

    fdf = df[
        df["model"].isin(sel_models)
        & df["source"].isin(sel_sources)
        & df["sentiment"].isin(sel_sentiments)
    ]

    if fdf.empty:
        st.warning("No reviews match the current filters.")
        st.stop()

    render_kpis(fdf)
    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Overview", "🧩 Aspects", "☁️ Word Clouds", "🔎 Explore & Live Demo"]
    )

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            sentiment_distribution_chart(fdf)
        with c2:
            sentiment_by_model_chart(fdf)
        trend_chart(fdf)

    with tab2:
        st.subheader("Aspect-Based Sentiment")
        summary = aspect_sentiment_summary(fdf)
        aspect_chart(summary)
        st.dataframe(
            summary.rename(columns={"avg_score": "avg sentiment"}).style.format({"avg sentiment": "{:.3f}"}),
            use_container_width=True,
        )

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Positive reviews")
            wordcloud_for(fdf, POSITIVE)
        with c2:
            st.subheader("Negative reviews")
            wordcloud_for(fdf, NEGATIVE)

    with tab4:
        st.subheader("Try it live")
        user_text = st.text_area(
            "Paste an EV review and analyze its sentiment:",
            value="The battery range is amazing but the charging network is terrible and service is slow.",
        )
        if st.button("Analyze"):
            score, label = analyze_sentiment(user_text)
            st.markdown(
                f"**Sentiment:** :{'green' if label == POSITIVE else 'red' if label == NEGATIVE else 'orange'}[{label}]  "
                f"(compound score: `{score:.3f}`)"
            )

        st.divider()
        st.subheader("Browse reviews")
        st.dataframe(
            fdf[["review_date", "model", "source", "rating", "sentiment", "sentiment_score", "review_text"]]
            .sort_values("review_date", ascending=False),
            use_container_width=True,
            height=350,
        )


if __name__ == "__main__":
    main()
