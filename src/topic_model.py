"""
Phase 3 — Topic Modeling
Uses BERTopic (with sentence-transformers) to discover latent topics.
Falls back to LDA (sklearn) if BERTopic is unavailable.

Run: python src/topic_model.py
"""

import os
import json
import sqlite3
import logging
import pickle
from pathlib import Path

import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")

DB_PATH   = os.getenv("DB_PATH", "data/news.db")
MODEL_DIR = Path("data/models")


# ── BERTopic ──────────────────────────────────────────────────────────────────

def run_bertopic(docs: list[str], min_topic_size: int = 5) -> tuple[list[int], dict]:
    """
    Fit BERTopic on docs.
    Returns (topic_ids, topic_info_dict)
    """
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer

    log.info("Encoding %d documents with sentence-transformers ...", len(docs))
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    topic_model = BERTopic(
        embedding_model=embedding_model,
        min_topic_size=min_topic_size,
        verbose=False,
        calculate_probabilities=False,
        language="english",
    )

    topics, _ = topic_model.fit_transform(docs)
    topic_info = topic_model.get_topic_info()

    # Save model for later use in app
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    topic_model.save(str(MODEL_DIR / "bertopic_model"))
    log.info("BERTopic model saved to %s", MODEL_DIR / "bertopic_model")

    # Build human-readable topic map: id → label
    topic_labels = {}
    for _, row in topic_info.iterrows():
        tid = row["Topic"]
        if tid == -1:
            topic_labels[tid] = "Uncategorized"
        else:
            # Top 3 keywords become the label
            words = topic_model.get_topic(tid)
            label = " · ".join([w for w, _ in words[:3]])
            topic_labels[tid] = label

    log.info("BERTopic found %d topics (+ outlier cluster)", len(topic_info) - 1)
    return topics, topic_labels


# ── LDA fallback ──────────────────────────────────────────────────────────────

def run_lda(docs: list[str], n_topics: int = 10) -> tuple[list[int], dict]:
    """Fallback topic modeling using sklearn LDA."""
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    from sklearn.decomposition import LatentDirichletAllocation

    log.info("Running LDA with %d topics ...", n_topics)
    vectorizer = CountVectorizer(
        stop_words="english",
        max_features=2000,
        ngram_range=(1, 2),
        min_df=2,
    )
    X = vectorizer.fit_transform(docs)
    feature_names = vectorizer.get_feature_names_out()

    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=20,
        learning_method="batch",
    )
    lda.fit(X)
    doc_topics = lda.transform(X).argmax(axis=1).tolist()

    # Build topic labels from top words
    topic_labels = {}
    for tid, component in enumerate(lda.components_):
        top_idx = component.argsort()[-5:][::-1]
        label = " · ".join([feature_names[i] for i in top_idx[:3]])
        topic_labels[tid] = label

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / "lda_model.pkl", "wb") as f:
        pickle.dump({"lda": lda, "vectorizer": vectorizer, "labels": topic_labels}, f)

    log.info("LDA complete — assigned %d topics", n_topics)
    return doc_topics, topic_labels


# ── Update DB ─────────────────────────────────────────────────────────────────

def save_topics(article_ids: list[str], topic_ids: list[int],
                topic_labels: dict, db_path: str = DB_PATH) -> None:
    """Write topic_id back to articles table and save label map."""
    conn = sqlite3.connect(db_path)

    # Ensure topic_label column exists
    try:
        conn.execute("ALTER TABLE articles ADD COLUMN topic_label TEXT")
    except Exception:
        pass  # column already exists

    for art_id, tid in zip(article_ids, topic_ids):
        label = topic_labels.get(tid, "Uncategorized")
        conn.execute(
            "UPDATE articles SET topic_id=?, topic_label=? WHERE id=?",
            (tid, label, art_id)
        )

    # Save label map as JSON for the app
    label_path = Path(db_path).parent / "topic_labels.json"
    with open(label_path, "w") as f:
        json.dump({str(k): v for k, v in topic_labels.items()}, f, indent=2)

    conn.commit()
    conn.close()
    log.info("Topic IDs written to database. Label map saved to %s", label_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_topic_modeling(db_path: str = DB_PATH, use_bertopic: bool = True) -> int:
    """Load articles from DB, run topic modeling, save results. Returns topic count."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT id, title, description, content FROM articles",
        conn
    )
    conn.close()

    if df.empty:
        log.warning("No articles in database. Run collector.py first.")
        return 0

    # Build document text (title + description for shorter, more focused docs)
    df["doc"] = (
        df["title"].fillna("") + " " +
        df["description"].fillna("")
    ).str.strip()

    docs = df["doc"].tolist()
    ids  = df["id"].tolist()

    log.info("Running topic modeling on %d documents ...", len(docs))

    if use_bertopic:
        try:
            topic_ids, topic_labels = run_bertopic(docs, min_topic_size=max(3, len(docs) // 20))
        except ImportError:
            log.warning("BERTopic not available, falling back to LDA")
            topic_ids, topic_labels = run_lda(docs)
    else:
        topic_ids, topic_labels = run_lda(docs)

    save_topics(ids, topic_ids, topic_labels, db_path)

    n_topics = len(set(t for t in topic_ids if t != -1))
    log.info("Done — %d unique topics discovered.", n_topics)
    return n_topics


if __name__ == "__main__":
    n = run_topic_modeling()
    print(f"\n✅  Topic modeling done — {n} topics discovered")
