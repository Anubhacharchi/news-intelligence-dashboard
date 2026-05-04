"""
Phase 1 — Data Collection
Fetches news articles from NewsAPI, stores them in SQLite.
Run standalone:  python src/collector.py
Or import:       from src.collector import NewsCollector
"""

import os
import sqlite3
import hashlib
import logging
from datetime import datetime, timezone

import requests
import feedparser
from dotenv import load_dotenv
from apscheduler.schedulers.blocking import BlockingScheduler

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DB_PATH = os.getenv("DB_PATH", "data/news.db")
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
MAX_ARTICLES = int(os.getenv("MAX_ARTICLES_PER_FETCH", 50))
SOURCES = os.getenv("NEWS_SOURCES", "bbc-news,cnn,techcrunch,reuters")

# Free RSS feeds as fallback (no API key needed)
RSS_FEEDS = [
    ("BBC News",     "http://feeds.bbci.co.uk/news/rss.xml"),
    ("Reuters",      "https://feeds.reuters.com/reuters/topNews"),
    ("TechCrunch",   "https://techcrunch.com/feed/"),
    ("Ars Technica", "https://feeds.arstechnica.com/arstechnica/index"),
    ("The Verge",    "https://www.theverge.com/rss/index.xml"),
]


# ── Database ──────────────────────────────────────────────────────────────────

def init_db(db_path: str = DB_PATH) -> None:
    """Create tables if they don't exist."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS articles (
            id            TEXT PRIMARY KEY,
            title         TEXT NOT NULL,
            description   TEXT,
            content       TEXT,
            url           TEXT,
            source        TEXT,
            published_at  TEXT,
            fetched_at    TEXT,
            sentiment     TEXT,
            sentiment_score REAL,
            keywords      TEXT,
            entities      TEXT,
            topic_id      INTEGER DEFAULT -1,
            summary       TEXT,
            processed     INTEGER DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()
    log.info("Database ready at %s", db_path)


def _article_id(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()


def save_articles(articles: list[dict], db_path: str = DB_PATH) -> int:
    """Insert new articles, skip duplicates. Returns count inserted."""
    conn = sqlite3.connect(db_path)
    inserted = 0
    for a in articles:
        try:
            conn.execute(
                """INSERT OR IGNORE INTO articles
                   (id, title, description, content, url, source, published_at, fetched_at)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (
                    a["id"], a["title"], a.get("description", ""),
                    a.get("content", ""), a["url"], a["source"],
                    a["published_at"], a["fetched_at"],
                ),
            )
            if conn.execute("SELECT changes()").fetchone()[0]:
                inserted += 1
        except Exception as e:
            log.warning("Skip article %s: %s", a.get("url", "?"), e)
    conn.commit()
    conn.close()
    return inserted


# ── Fetchers ──────────────────────────────────────────────────────────────────

def fetch_newsapi(api_key: str, sources: str = SOURCES, page_size: int = MAX_ARTICLES) -> list[dict]:
    """Fetch from NewsAPI (requires free key)."""
    url = "https://newsapi.org/v2/top-headlines"
    params = {"sources": sources, "pageSize": page_size, "apiKey": api_key}
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        now = datetime.now(timezone.utc).isoformat()
        articles = []
        for item in data.get("articles", []):
            if not item.get("url"):
                continue
            articles.append({
                "id":           _article_id(item["url"]),
                "title":        item.get("title", "")[:512],
                "description":  item.get("description", "")[:1024],
                "content":      item.get("content", "")[:4096],
                "url":          item["url"],
                "source":       item.get("source", {}).get("name", "Unknown"),
                "published_at": item.get("publishedAt", now),
                "fetched_at":   now,
            })
        log.info("NewsAPI → %d articles", len(articles))
        return articles
    except Exception as e:
        log.error("NewsAPI error: %s", e)
        return []


def fetch_rss(feeds: list[tuple] = RSS_FEEDS) -> list[dict]:
    """Fetch from RSS feeds (no API key needed)."""
    now = datetime.now(timezone.utc).isoformat()
    articles = []
    for source_name, feed_url in feeds:
        try:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries[:20]:
                url = entry.get("link", "")
                if not url:
                    continue
                articles.append({
                    "id":           _article_id(url),
                    "title":        entry.get("title", "")[:512],
                    "description":  entry.get("summary", "")[:1024],
                    "content":      entry.get("summary", "")[:4096],
                    "url":          url,
                    "source":       source_name,
                    "published_at": entry.get("published", now),
                    "fetched_at":   now,
                })
            log.info("RSS %-15s → %d entries", source_name, len(feed.entries[:20]))
        except Exception as e:
            log.warning("RSS %s error: %s", source_name, e)
    return articles


# ── Main collector ────────────────────────────────────────────────────────────

class NewsCollector:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        init_db(db_path)

    def collect(self) -> int:
        """Fetch from all sources and save. Returns total new articles."""
        articles = []

        # Try NewsAPI first if key is configured
        if NEWS_API_KEY and NEWS_API_KEY != "your_newsapi_key_here":
            articles += fetch_newsapi(NEWS_API_KEY)

        # Always collect from RSS (free, no key needed)
        articles += fetch_rss()

        # Deduplicate within batch
        seen = set()
        unique = []
        for a in articles:
            if a["id"] not in seen:
                seen.add(a["id"])
                unique.append(a)

        inserted = save_articles(unique, self.db_path)
        log.info("Saved %d new articles (total fetched: %d)", inserted, len(unique))
        return inserted


def run_scheduler(interval_minutes: int = 30):
    """Run continuous collection on a schedule."""
    collector = NewsCollector()
    collector.collect()  # immediate first run

    scheduler = BlockingScheduler()
    scheduler.add_job(collector.collect, "interval", minutes=interval_minutes)
    log.info("Scheduler started — collecting every %d minutes", interval_minutes)
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Scheduler stopped.")


if __name__ == "__main__":
    import sys
    if "--schedule" in sys.argv:
        interval = int(os.getenv("FETCH_INTERVAL_MINUTES", 30))
        run_scheduler(interval)
    else:
        c = NewsCollector()
        n = c.collect()
        print(f"\n✅  Collected {n} new articles → {DB_PATH}")
