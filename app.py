"""
Phase 5 — Streamlit Dashboard
Run: streamlit run app.py
"""

import os
import sys
import json
import sqlite3
from pathlib import Path
from io import BytesIO

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))
from db_utils import (
    get_articles, get_stats, get_sentiment_over_time,
    get_top_sources, get_topic_distribution,
    get_all_keywords, get_filter_options
)

load_dotenv()
DB_PATH = os.getenv("DB_PATH", "data/news.db")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart News Intelligence Dashboard",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #1A5276;
    }
    .article-card {
        background: white;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
        border: 1px solid #e0e0e0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .sentiment-positive { color: #27ae60; font-weight: 600; }
    .sentiment-negative { color: #e74c3c; font-weight: 600; }
    .sentiment-neutral  { color: #7f8c8d; font-weight: 600; }
    .keyword-tag {
        display: inline-block;
        background: #eaf3fb;
        color: #1A5276;
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 12px;
        margin: 2px;
    }
    h1 { color: #1A5276 !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

SENTIMENT_COLORS = {"positive": "#27ae60", "negative": "#e74c3c", "neutral": "#95a5a6"}

def sentiment_badge(label: str) -> str:
    cls = f"sentiment-{label}"
    icon = {"positive": "▲", "negative": "▼", "neutral": "●"}.get(label, "●")
    return f'<span class="{cls}">{icon} {label.capitalize()}</span>'


def check_db_exists() -> bool:
    return Path(DB_PATH).exists()


def get_wordcloud_fig(freq: dict):
    """Generate word cloud using matplotlib and return as Plotly figure."""
    try:
        from wordcloud import WordCloud
        import matplotlib.pyplot as plt

        if not freq:
            return None

        wc = WordCloud(
            width=800, height=400,
            background_color="white",
            colormap="Blues",
            max_words=80,
            prefer_horizontal=0.7,
        ).generate_from_frequencies(freq)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        plt.tight_layout(pad=0)
        return fig
    except Exception:
        return None


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/news.png", width=60)
    st.title("News Intelligence")
    st.markdown("---")

    if not check_db_exists():
        st.error("No database found.\nRun `python src/collector.py` first.")
        st.stop()

    filter_opts = get_filter_options(DB_PATH)

    st.subheader("🔍 Filters")

    keyword = st.text_input("Search keyword", placeholder="e.g. AI, climate, economy")

    sentiment_filter = st.selectbox(
        "Sentiment", ["All", "Positive", "Negative", "Neutral"]
    )

    source_filter = st.selectbox("Source", filter_opts["sources"])

    topic_filter = st.selectbox("Topic", filter_opts["topics"])

    st.markdown("---")
    st.subheader("⚙️ Pipeline")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Fetch News", use_container_width=True):
            with st.spinner("Fetching ..."):
                from collector import NewsCollector
                c = NewsCollector(DB_PATH)
                n = c.collect()
                st.success(f"+{n} articles")
    with col2:
        if st.button("🧠 Run NLP", use_container_width=True):
            with st.spinner("Processing ..."):
                from nlp_pipeline import run_pipeline
                n = run_pipeline(DB_PATH, batch_size=100)
                st.success(f"{n} done")

    if st.button("📝 Summarize (LLM)", use_container_width=True):
        with st.spinner("Calling Groq API ..."):
            from summarizer import run_summarizer
            n = run_summarizer(DB_PATH, limit=20)
            st.success(f"{n} summarized")

    if st.button("🗂️ Topic Model", use_container_width=True):
        with st.spinner("Running BERTopic ..."):
            from topic_model import run_topic_modeling
            n = run_topic_modeling(DB_PATH)
            st.success(f"{n} topics found")

    st.markdown("---")
    st.caption("Smart News Intelligence Dashboard\nBuilt with spaCy · BERTopic · Groq · Streamlit")


# ── Main dashboard ─────────────────────────────────────────────────────────────

st.title("📰 Smart News Intelligence Dashboard")

# Stats row
stats = get_stats(DB_PATH)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Articles", f"{stats['total']:,}")
c2.metric("NLP Processed", f"{stats['processed']:,}")
c3.metric("Summarized", f"{stats['summarized']:,}")
c4.metric("News Sources", stats['sources'])
c5.metric("Topics Found", stats['topics'])

st.markdown("---")

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Articles", "📊 Analytics", "🗺️ Topics", "☁️ Keywords", "🔎 Entities"
])


# ── Tab 1: Article Feed ────────────────────────────────────────────────────────

with tab1:
    df = get_articles(
        DB_PATH,
        sentiment=sentiment_filter,
        source=source_filter,
        topic=topic_filter,
        keyword=keyword,
        limit=100,
    )

    st.markdown(f"**{len(df)} articles** matching filters")

    if df.empty:
        st.info("No articles found. Try adjusting filters or run the collector.")
    else:
        for _, row in df.head(30).iterrows():
            with st.container():
                col_main, col_meta = st.columns([4, 1])

                with col_main:
                    title = row.get("title", "No title")
                    url = row.get("url", "#")
                    st.markdown(f"**[{title}]({url})**")

                    # Summary
                    summary = row.get("summary", "")
                    desc = row.get("description", "")
                    display_text = summary if summary and not summary.startswith("[Auto") else desc
                    if display_text:
                        st.caption(str(display_text)[:300])

                    # Keywords
                    kws = row.get("keywords", [])
                    if isinstance(kws, list) and kws:
                        kw_html = " ".join(
                            f'<span class="keyword-tag">{k}</span>'
                            for k in kws[:6]
                        )
                        st.markdown(kw_html, unsafe_allow_html=True)

                with col_meta:
                    sentiment = str(row.get("sentiment", "neutral") or "neutral")
                    st.markdown(sentiment_badge(sentiment), unsafe_allow_html=True)

                    score = row.get("sentiment_score")
                    if score is not None:
                        st.caption(f"Score: {score:+.2f}")

                    source = row.get("source", "")
                    if source:
                        st.caption(f"📰 {source}")

                    pub = row.get("published_at")
                    if pub is not None:
                        try:
                            st.caption(str(pub)[:10])
                        except Exception:
                            pass

                st.markdown("---")


# ── Tab 2: Analytics ───────────────────────────────────────────────────────────

with tab2:
    col_l, col_r = st.columns(2)

    with col_l:
        # Sentiment over time
        sot = get_sentiment_over_time(DB_PATH)
        if not sot.empty:
            pivot = sot.pivot_table(index="date", columns="sentiment", values="count", fill_value=0).reset_index()
            fig = px.area(
                pivot, x="date",
                y=[c for c in ["positive", "neutral", "negative"] if c in pivot.columns],
                color_discrete_map=SENTIMENT_COLORS,
                title="Sentiment Trend Over Time",
                labels={"value": "Articles", "date": "Date"},
            )
            fig.update_layout(legend_title="Sentiment", hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough data for sentiment trend. Run NLP pipeline first.")

    with col_r:
        # Sources bar chart
        src_df = get_top_sources(DB_PATH)
        if not src_df.empty:
            fig = px.bar(
                src_df, x="count", y="source", orientation="h",
                title="Articles by Source",
                color="count",
                color_continuous_scale="Blues",
                labels={"count": "Articles", "source": ""},
            )
            fig.update_layout(showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

    # Sentiment pie
    df_all = get_articles(DB_PATH, limit=500)
    if not df_all.empty and "sentiment" in df_all.columns:
        sent_counts = df_all["sentiment"].value_counts().reset_index()
        sent_counts.columns = ["sentiment", "count"]
        fig_pie = px.pie(
            sent_counts, names="sentiment", values="count",
            title="Overall Sentiment Distribution",
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            hole=0.4,
        )
        st.plotly_chart(fig_pie, use_container_width=True)


# ── Tab 3: Topics ──────────────────────────────────────────────────────────────

with tab3:
    topic_df = get_topic_distribution(DB_PATH)
    if topic_df.empty or (len(topic_df) == 1 and topic_df.iloc[0]["topic"] == "Uncategorized"):
        st.info("Topics not yet modeled. Click **Topic Model** in the sidebar.")
    else:
        fig_topics = px.treemap(
            topic_df,
            path=["topic"],
            values="count",
            title="Topic Distribution (Treemap)",
            color="count",
            color_continuous_scale="Blues",
        )
        st.plotly_chart(fig_topics, use_container_width=True)

        st.markdown("### Articles per Topic")
        fig_bar = px.bar(
            topic_df.head(15), x="count", y="topic", orientation="h",
            labels={"count": "Articles", "topic": "Topic"},
            color="count", color_continuous_scale="Teal",
        )
        fig_bar.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_bar, use_container_width=True)


# ── Tab 4: Keywords / Word Cloud ───────────────────────────────────────────────

with tab4:
    freq = get_all_keywords(DB_PATH)
    if not freq:
        st.info("No keywords extracted yet. Run the NLP pipeline first.")
    else:
        # Word cloud
        wc_fig = get_wordcloud_fig(freq)
        if wc_fig:
            st.pyplot(wc_fig)

        # Top keywords bar chart
        top_kw = pd.DataFrame(list(freq.items())[:30], columns=["keyword", "count"])
        fig_kw = px.bar(
            top_kw, x="count", y="keyword", orientation="h",
            title="Top 30 Keywords",
            color="count",
            color_continuous_scale="Purples",
        )
        fig_kw.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_kw, use_container_width=True)


# ── Tab 5: Named Entities ──────────────────────────────────────────────────────

with tab5:
    df_ents = get_articles(DB_PATH, limit=200)
    if df_ents.empty:
        st.info("No articles available.")
    else:
        # Aggregate entities
        entity_freq: dict = {}
        entity_type_freq: dict = {}

        for ents in df_ents["entities"]:
            if not isinstance(ents, dict):
                continue
            for etype, values in ents.items():
                entity_type_freq[etype] = entity_type_freq.get(etype, 0) + len(values)
                for v in values:
                    key = (etype, v)
                    entity_freq[key] = entity_freq.get(key, 0) + 1

        if not entity_freq:
            st.info("No entities extracted. Run NLP pipeline first.")
        else:
            # Entity type breakdown
            et_df = pd.DataFrame(
                list(entity_type_freq.items()), columns=["type", "count"]
            ).sort_values("count", ascending=False)

            fig_et = px.bar(
                et_df, x="type", y="count",
                title="Entity Types Distribution",
                color="count", color_continuous_scale="Oranges",
                labels={"type": "Entity Type", "count": "Mentions"},
            )
            fig_et.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_et, use_container_width=True)

            # Top entities per type
            selected_type = st.selectbox(
                "Explore entities by type",
                sorted(entity_type_freq.keys(), key=lambda x: -entity_type_freq[x])
            )
            filtered = [
                {"entity": v, "count": c}
                for (t, v), c in entity_freq.items()
                if t == selected_type
            ]
            if filtered:
                top_ents = sorted(filtered, key=lambda x: -x["count"])[:20]
                ent_df = pd.DataFrame(top_ents)
                fig_ents = px.bar(
                    ent_df, x="count", y="entity", orientation="h",
                    title=f"Top {selected_type} Entities",
                    color="count", color_continuous_scale="Blues",
                )
                fig_ents.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_ents, use_container_width=True)
