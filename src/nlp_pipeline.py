"""
Phase 2 — NLP Pipeline
Runs NER (spaCy), Sentiment (VADER + rules), Keyword extraction (KeyBERT / TF-IDF)
on all unprocessed articles in the database.

Run: python src/nlp_pipeline.py
"""

import os
import json
import sqlite3
import logging
from typing import Optional

import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")

DB_PATH = os.getenv("DB_PATH", "data/news.db")


# ── Lazy-loaded models (only loaded when needed) ───────────────────────────────

_nlp = None
_vader = None
_keybert = None


def get_spacy():
    global _nlp
    if _nlp is None:
        try:
            import spacy
            try:
                _nlp = spacy.load("en_core_web_sm")
            except OSError:
                log.info("Downloading spaCy model en_core_web_sm ...")
                import subprocess, sys
                subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
                _nlp = spacy.load("en_core_web_sm")
            log.info("spaCy loaded")
        except ImportError:
            log.warning("spaCy not installed — skipping NER")
    return _nlp


def get_vader():
    global _vader
    if _vader is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            import nltk
            try:
                nltk.data.find("vader_lexicon")
            except LookupError:
                nltk.download("vader_lexicon", quiet=True)
            _vader = SentimentIntensityAnalyzer()
            log.info("VADER loaded")
        except ImportError:
            log.warning("vaderSentiment not installed — skipping sentiment")
    return _vader


def get_keybert():
    global _keybert
    if _keybert is None:
        try:
            from keybert import KeyBERT
            _keybert = KeyBERT(model="all-MiniLM-L6-v2")
            log.info("KeyBERT loaded")
        except ImportError:
            log.warning("keybert not installed — will use TF-IDF fallback")
    return _keybert


# ── NER ────────────────────────────────────────────────────────────────────────

def extract_entities(text: str) -> dict:
    """
    Returns dict of entity type → list of unique entity strings.
    Example: {"ORG": ["Google", "Apple"], "GPE": ["India"]}
    """
    nlp = get_spacy()
    if not nlp or not text:
        return {}
    doc = nlp(text[:5000])  # spaCy limit
    entities = {}
    for ent in doc.ents:
        label = ent.label_
        value = ent.text.strip()
        if len(value) < 2 or value.isdigit():
            continue
        entities.setdefault(label, [])
        if value not in entities[label]:
            entities[label].append(value)
    # Keep most useful labels
    keep = {"PERSON", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "LAW", "NORP"}
    return {k: v for k, v in entities.items() if k in keep}


# ── Sentiment ─────────────────────────────────────────────────────────────────

def analyze_sentiment(text: str) -> tuple[str, float]:
    """
    Returns (label, compound_score).
    label: 'positive' | 'negative' | 'neutral'
    compound: -1.0 to +1.0
    """
    vader = get_vader()
    if not vader or not text:
        return "neutral", 0.0
    scores = vader.polarity_scores(text)
    compound = scores["compound"]
    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"
    return label, round(compound, 4)


# ── Keywords ──────────────────────────────────────────────────────────────────

def extract_keywords_keybert(text: str, top_n: int = 8) -> list[str]:
    """KeyBERT — semantic keyword extraction using sentence embeddings."""
    kb = get_keybert()
    if not kb or not text or len(text) < 50:
        return []
    try:
        keywords = kb.extract_keywords(
            text,
            keyphrase_ngram_range=(1, 2),
            stop_words="english",
            top_n=top_n,
            use_mmr=True,
            diversity=0.5,
        )
        return [kw for kw, _ in keywords]
    except Exception as e:
        log.warning("KeyBERT error: %s", e)
        return []


def extract_keywords_tfidf(texts: list[str], top_n: int = 8) -> list[list[str]]:
    """TF-IDF fallback — works on a corpus of texts."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    try:
        vec = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=500,
            min_df=1,
        )
        tfidf = vec.fit_transform(texts)
        features = vec.get_feature_names_out()
        result = []
        for row in tfidf:
            arr = row.toarray().flatten()
            top_idx = arr.argsort()[-top_n:][::-1]
            result.append([features[i] for i in top_idx if arr[i] > 0])
        return result
    except Exception as e:
        log.warning("TF-IDF error: %s", e)
        return [[] for _ in texts]


def extract_keywords(text: str) -> list[str]:
    """Try KeyBERT, fall back to TF-IDF on single document."""
    kws = extract_keywords_keybert(text)
    if kws:
        return kws
    result = extract_keywords_tfidf([text])
    return result[0] if result else []


# ── Pipeline runner ────────────────────────────────────────────────────────────

def process_article(title: str, description: str, content: str) -> dict:
    """Run full NLP on one article. Returns dict of results."""
    text = " ".join(filter(None, [title, description, content]))

    sentiment_label, sentiment_score = analyze_sentiment(text)
    entities = extract_entities(text)
    keywords = extract_keywords(text)

    return {
        "sentiment": sentiment_label,
        "sentiment_score": sentiment_score,
        "entities": json.dumps(entities),
        "keywords": json.dumps(keywords),
    }


def run_pipeline(db_path: str = DB_PATH, batch_size: int = 100) -> int:
    """Process all unprocessed articles. Returns count processed."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT id, title, description, content FROM articles WHERE processed = 0 LIMIT ?",
        conn, params=(batch_size,)
    )
    if df.empty:
        log.info("No unprocessed articles found.")
        conn.close()
        return 0

    log.info("Processing %d articles ...", len(df))
    processed = 0

    for _, row in df.iterrows():
        result = process_article(row["title"], row["description"] or "", row["content"] or "")
        conn.execute(
            """UPDATE articles SET
               sentiment=?, sentiment_score=?, entities=?, keywords=?, processed=1
               WHERE id=?""",
            (result["sentiment"], result["sentiment_score"],
             result["entities"], result["keywords"], row["id"])
        )
        processed += 1
        if processed % 10 == 0:
            conn.commit()
            log.info("  ... %d/%d done", processed, len(df))

    conn.commit()
    conn.close()
    log.info("NLP pipeline complete — processed %d articles.", processed)
    return processed


if __name__ == "__main__":
    n = run_pipeline()
    print(f"\n✅  NLP pipeline done — processed {n} articles")
