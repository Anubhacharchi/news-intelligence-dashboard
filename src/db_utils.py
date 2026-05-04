"""
Database utility — shared helpers for querying articles.
Used by the Streamlit app and other modules.
"""

import os
import json
import sqlite3
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()
DB_PATH = os.getenv("DB_PATH", "data/news.db")


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def get_articles(
    db_path: str = DB_PATH,
    sentiment: str = "All",
    source: str = "All",
    topic: str = "All",
    keyword: str = "",
    limit: int = 200,
) -> pd.DataFrame:
    """Load articles with optional filters."""
    query = "SELECT * FROM articles WHERE 1=1"
    params = []

    if sentiment != "All":
        query += " AND sentiment = ?"
        params.append(sentiment.lower())

    if source != "All":
        query += " AND source = ?"
        params.append(source)

    if topic != "All":
        query += " AND (topic_label = ? OR CAST(topic_id AS TEXT) = ?)"
        params.extend([topic, topic])

    if keyword:
        query += " AND (title LIKE ? OR description LIKE ? OR keywords LIKE ?)"
        kw = f"%{keyword}%"
        params.extend([kw, kw, kw])

    query += " ORDER BY published_at DESC LIMIT ?"
    params.append(limit)

    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()

    # Parse JSON columns
    for col in ["entities", "keywords"]:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: json.loads(x) if x else {})

    # Parse dates
    if "published_at" in df.columns:
        df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)

    return df


def get_stats(db_path: str = DB_PATH) -> dict:
    """Return summary statistics for the dashboard header."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    total = cur.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    processed = cur.execute("SELECT COUNT(*) FROM articles WHERE processed=1").fetchone()[0]
    summarized = cur.execute("SELECT COUNT(*) FROM articles WHERE summary IS NOT NULL AND summary != ''").fetchone()[0]
    sources = cur.execute("SELECT COUNT(DISTINCT source) FROM articles").fetchone()[0]
    topics = cur.execute("SELECT COUNT(DISTINCT topic_id) FROM articles WHERE topic_id > -1").fetchone()[0]

    conn.close()
    return {
        "total": total,
        "processed": processed,
        "summarized": summarized,
        "sources": sources,
        "topics": topics,
    }


def get_sentiment_over_time(db_path: str = DB_PATH) -> pd.DataFrame:
    """Daily sentiment distribution for trend chart."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """SELECT DATE(published_at) as date, sentiment, COUNT(*) as count
           FROM articles
           WHERE sentiment IS NOT NULL
           GROUP BY date, sentiment
           ORDER BY date""",
        conn
    )
    conn.close()
    return df


def get_top_sources(db_path: str = DB_PATH, n: int = 10) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT source, COUNT(*) as count FROM articles GROUP BY source ORDER BY count DESC LIMIT ?",
        conn, params=(n,)
    )
    conn.close()
    return df


def get_topic_distribution(db_path: str = DB_PATH) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """SELECT COALESCE(topic_label, 'Uncategorized') as topic,
                  COUNT(*) as count
           FROM articles
           GROUP BY topic
           ORDER BY count DESC
           LIMIT 20""",
        conn
    )
    conn.close()
    return df


def get_all_keywords(db_path: str = DB_PATH, n: int = 100) -> dict:
    """Return keyword → frequency dict for word cloud."""
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT keywords FROM articles WHERE keywords IS NOT NULL").fetchall()
    conn.close()

    freq = {}
    for (kw_json,) in rows:
        try:
            kws = json.loads(kw_json)
            if isinstance(kws, list):
                for kw in kws:
                    if isinstance(kw, str) and len(kw) > 2:
                        freq[kw] = freq.get(kw, 0) + 1
        except Exception:
            pass

    return dict(sorted(freq.items(), key=lambda x: x[1], reverse=True)[:n])


def get_filter_options(db_path: str = DB_PATH) -> dict:
    """Get unique values for sidebar filters."""
    conn = sqlite3.connect(db_path)
    sources = [r[0] for r in conn.execute(
        "SELECT DISTINCT source FROM articles WHERE source IS NOT NULL ORDER BY source"
    ).fetchall()]
    topics = [r[0] for r in conn.execute(
        "SELECT DISTINCT topic_label FROM articles WHERE topic_label IS NOT NULL ORDER BY topic_label"
    ).fetchall()]
    conn.close()
    return {"sources": ["All"] + sources, "topics": ["All"] + topics}
