"""
Phase 4 — LLM Summarization
Summarizes articles using Groq API (free, fast) via LangChain.
Includes caching to avoid re-summarizing the same article twice.

Run: python src/summarizer.py
"""

import os
import json
import sqlite3
import hashlib
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")

DB_PATH      = os.getenv("DB_PATH", "data/news.db")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
CACHE_FILE   = Path("data/summary_cache.json")

# Groq model — fast and free tier available
GROQ_MODEL = "llama3-8b-8192"


# ── Cache ─────────────────────────────────────────────────────────────────────

def load_cache() -> dict:
    if CACHE_FILE.exists():
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}


def save_cache(cache: dict) -> None:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f)


def cache_key(title: str, description: str) -> str:
    return hashlib.md5(f"{title}::{description}".encode()).hexdigest()


# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a professional news analyst. Your job is to write concise,
accurate summaries of news articles. Always be objective and factual.
Format your response as exactly 3 sentences:
1. What happened (the main event or finding)
2. Who is involved and why it matters
3. What are the potential implications or next steps"""

USER_PROMPT_TEMPLATE = """Please summarize this news article:

Title: {title}

Content: {content}

Write exactly 3 sentences covering: what happened, who is involved, and the implications."""


# ── LLM clients ───────────────────────────────────────────────────────────────

def summarize_with_groq(title: str, content: str) -> Optional[str]:
    """Use Groq API (free tier) for summarization."""
    try:
        from langchain_groq import ChatGroq
        from langchain_core.messages import SystemMessage, HumanMessage

        llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model_name=GROQ_MODEL,
            temperature=0.3,
            max_tokens=300,
        )
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=USER_PROMPT_TEMPLATE.format(
                title=title,
                content=content[:3000]  # stay within context limit
            ))
        ]
        response = llm.invoke(messages)
        return response.content.strip()
    except ImportError:
        log.warning("langchain-groq not installed")
        return None
    except Exception as e:
        log.error("Groq API error: %s", e)
        return None


def summarize_with_openai(title: str, content: str) -> Optional[str]:
    """OpenAI fallback."""
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if not openai_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=openai_key)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": USER_PROMPT_TEMPLATE.format(
                    title=title, content=content[:3000]
                )}
            ],
            max_tokens=300,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        log.error("OpenAI error: %s", e)
        return None


def summarize_fallback(title: str, description: str) -> str:
    """
    Rule-based fallback when no API key is configured.
    Extracts the first 2-3 sentences from description.
    """
    text = description or title
    sentences = text.replace("...", ".").split(". ")
    summary = ". ".join(s.strip() for s in sentences[:3] if s.strip())
    if not summary.endswith("."):
        summary += "."
    return f"[Auto-summary] {summary}"


# ── Main summarizer ───────────────────────────────────────────────────────────

def summarize_article(title: str, description: str, content: str, cache: dict) -> str:
    """Summarize one article, using cache if available."""
    key = cache_key(title, description)
    if key in cache:
        return cache[key]

    text = content or description or ""

    # Try LLM providers in order
    summary = None
    if GROQ_API_KEY and GROQ_API_KEY != "your_groq_api_key_here":
        summary = summarize_with_groq(title, text)

    if not summary:
        summary = summarize_with_openai(title, text)

    if not summary:
        summary = summarize_fallback(title, description)

    cache[key] = summary
    return summary


def run_summarizer(db_path: str = DB_PATH, limit: int = 50) -> int:
    """Summarize unsummarized articles. Returns count processed."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """SELECT id, title, description, content
           FROM articles
           WHERE summary IS NULL OR summary = ''
           LIMIT ?""",
        conn, params=(limit,)
    )

    if df.empty:
        log.info("All articles already summarized.")
        conn.close()
        return 0

    log.info("Summarizing %d articles ...", len(df))
    cache = load_cache()
    processed = 0

    for _, row in df.iterrows():
        summary = summarize_article(
            row["title"],
            row["description"] or "",
            row["content"] or "",
            cache,
        )
        conn.execute(
            "UPDATE articles SET summary=? WHERE id=?",
            (summary, row["id"])
        )
        processed += 1
        if processed % 5 == 0:
            conn.commit()
            save_cache(cache)
            log.info("  Summarized %d/%d", processed, len(df))

    conn.commit()
    conn.close()
    save_cache(cache)
    log.info("Summarization complete — %d articles processed", processed)
    return processed


if __name__ == "__main__":
    n = run_summarizer()
    mode = "Groq LLM" if (GROQ_API_KEY and GROQ_API_KEY != "your_groq_api_key_here") else "fallback"
    print(f"\n✅  Summarization done ({mode}) — {n} articles processed")
