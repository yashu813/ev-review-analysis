# 🔋 Electric Vehicle (EV) Review Analysis

Turn thousands of unstructured EV customer reviews into structured, actionable
insights using Natural Language Processing (NLP) and Sentiment Analysis — served
through an interactive **Streamlit** web app.

## Problem

Electric vehicles (Tesla, Tata Nexon EV, MG ZS EV, Nissan Leaf, ...) receive
huge volumes of customer reviews across Amazon, CarDekho, Twitter/X, YouTube and
more. This text is:

- **Massive & unstructured** — impossible to read manually.
- **Mixed in sentiment** — hard to tell overall satisfaction.
- **Full of hidden aspects** — buyers praise/complain about *specific* things
  (battery range, charging, price, performance, comfort, service).

**How do we automatically convert this raw text into insights — is sentiment
positive or negative, and about which aspects?**

## Solution

An end-to-end NLP pipeline:

1. **Data** — a realistic EV reviews dataset (`data/ev_reviews.csv`) with model,
   source, date, rating, and free-text review.
2. **Preprocessing** (`src/preprocess.py`) — lowercasing, URL/punctuation
   removal, stopword removal, lemmatization (NLTK).
3. **Sentiment analysis** (`src/sentiment.py`) — VADER (rule-based) scores each
   review as Positive / Negative / Neutral. An optional ML classifier
   (TF-IDF + Logistic Regression) is provided in `src/train_model.py`.
4. **Aspect extraction** (`src/sentiment.py`) — keyword-based detection of
   aspects (battery, charging, price, ...) with per-aspect sentiment, revealing
   what buyers love vs criticize.
5. **Visualization & app** (`app.py`) — Streamlit dashboard: KPIs, sentiment
   distribution, sentiment by model, aspect breakdown, word clouds, time trends,
   and a live "analyze your own review" demo.

## Project Structure

```
ev-review-analysis/
├── app.py                    # Streamlit web app
├── data/
│   └── ev_reviews.csv        # dataset (generated)
├── src/
│   ├── generate_dataset.py   # creates the reviews dataset
│   ├── preprocess.py         # text cleaning / tokenization
│   ├── sentiment.py          # VADER sentiment + aspect extraction
│   └── train_model.py        # optional TF-IDF + LogisticRegression model
├── notebooks/
│   └── analysis.ipynb        # exploratory analysis
├── requirements.txt
└── README.md
```

## Quickstart

```bash
# 1. Install dependencies (a virtualenv is recommended)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Generate the dataset
python src/generate_dataset.py

# 3. (optional) Train the ML classifier and see accuracy
python -m src.train_model

# 4. Launch the web app
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Tech Stack

Python · pandas · NLTK (VADER, stopwords, lemmatizer) · scikit-learn ·
Matplotlib · WordCloud · Streamlit

## Notes

- The dataset is **synthetically generated** so the project is self-contained and
  reproducible. To use real data, replace `data/ev_reviews.csv` with a CSV having
  a `review_text` column (a `model`, `source`, `review_date`, `rating` column is
  optional but enables more charts).
- The first run downloads small NLTK data files (VADER lexicon, stopwords,
  wordnet) automatically.
