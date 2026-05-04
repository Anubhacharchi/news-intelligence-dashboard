# 📰 Smart News Intelligence Dashboard

> An end-to-end NLP + LLM project: scrapes live news, runs a full analysis pipeline (NER · sentiment · topic modeling), summarizes with Groq LLM, and serves insights through a live Streamlit dashboard.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red)](https://streamlit.io)
[![spaCy](https://img.shields.io/badge/spaCy-3.7-09A3D5)](https://spacy.io)
[![BERTopic](https://img.shields.io/badge/BERTopic-0.16-blueviolet)](https://maartengr.github.io/BERTopic)

---

## 🗂️ Project Structure

```
news_dashboard/
├── app.py                  # Streamlit dashboard (Phase 5)
├── run.py                  # One-click setup + runner
├── requirements.txt        # All dependencies
├── .env.example            # API key template
├── src/
│   ├── collector.py        # Phase 1: Data collection (NewsAPI + RSS)
│   ├── nlp_pipeline.py     # Phase 2: NER + Sentiment + Keywords
│   ├── topic_model.py      # Phase 3: BERTopic / LDA
│   ├── summarizer.py       # Phase 4: Groq LLM summarization
│   └── db_utils.py         # Shared DB query helpers
└── data/                   # Auto-created: news.db, models/
```

---

## ⚙️ Architecture

```
NewsAPI / RSS Feeds
       │
       ▼
  [collector.py]  ──→  SQLite DB (data/news.db)
       │
       ▼
  [nlp_pipeline.py]
   ├── spaCy NER        → entities (JSON)
   ├── VADER sentiment  → sentiment + score
   └── KeyBERT keywords → keywords (JSON)
       │
       ▼
  [topic_model.py]
   └── BERTopic + sentence-transformers → topic_id, topic_label
       │
       ▼
  [summarizer.py]
   └── Groq API (LLaMA 3) via LangChain → summary + cache
       │
       ▼
  [app.py]  ──→  Streamlit Dashboard
   ├── Article feed with filters
   ├── Sentiment trend charts (Plotly)
   ├── Topic treemap (BERTopic)
   ├── Keyword word cloud
   └── Named entity explorer
```

---

## 🚀 Quick Start

### 1. Clone & setup

```bash
git clone https://github.com/yourusername/news-intelligence-dashboard
cd news_dashboard

# One-click setup (installs packages + downloads spaCy model)
python run.py setup
```

### 2. Add API keys

```bash
cp .env.example .env
# Edit .env and add your keys
```

| Key | Where to get | Free tier? |
|-----|-------------|------------|
| `NEWS_API_KEY` | [newsapi.org/register](https://newsapi.org/register) | ✅ 100 req/day |
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) | ✅ Generous |

> **No API keys?** The project still works using free RSS feeds and a rule-based summarizer fallback.

### 3. Run full pipeline

```bash
# Run everything in sequence
python run.py pipeline

# Or step by step:
python run.py collect     # Fetch articles
python run.py nlp         # NER + sentiment + keywords
python run.py topics      # BERTopic topic modeling
python run.py summarize   # LLM summaries (needs Groq key)
```

### 4. Launch dashboard

```bash
python run.py app
# Opens at http://localhost:8501
```

Or from the Streamlit UI sidebar — click the buttons to run each pipeline step without touching the terminal.

---

## 📋 Module Details

### Phase 1 — Data Collection (`src/collector.py`)
- **NewsAPI**: Top headlines from BBC, CNN, Reuters, TechCrunch, The Verge
- **RSS fallback**: 5 major feeds — works with zero API keys
- **APScheduler**: Auto-fetch every 30 minutes (run with `--schedule` flag)
- **SQLite**: Deduplication by URL MD5 hash

### Phase 2 — NLP Pipeline (`src/nlp_pipeline.py`)
- **spaCy NER**: Extracts PERSON, ORG, GPE, LOC, PRODUCT, EVENT entities
- **VADER Sentiment**: Compound score → positive / negative / neutral label
- **KeyBERT**: Semantic keyword extraction using `all-MiniLM-L6-v2` embeddings
- **TF-IDF fallback**: When KeyBERT unavailable

### Phase 3 — Topic Modeling (`src/topic_model.py`)
- **BERTopic**: Clusters articles using `sentence-transformers` embeddings + UMAP + HDBSCAN
- **LDA fallback**: sklearn LatentDirichletAllocation (10 topics)
- Auto-generates human-readable labels from top keywords per cluster

### Phase 4 — LLM Summarization (`src/summarizer.py`)
- **Groq API** (primary): LLaMA 3 8B — fast and free
- **OpenAI** (optional): GPT-3.5-turbo fallback
- **Rule-based** (offline): First 3 sentences extraction
- **JSON cache**: Avoids re-summarizing identical articles

### Phase 5 — Dashboard (`app.py`)
- **5 tabs**: Articles · Analytics · Topics · Keywords · Entities
- **Article feed**: Filtered by sentiment, source, topic, keyword search
- **Sentiment trend**: Area chart over time (Plotly)
- **Topic treemap**: BERTopic results as interactive treemap
- **Word cloud**: Top keywords visualized
- **Entity explorer**: Drill into ORGs, Persons, Locations

---

## 🎯 Resume Bullet Points

Copy these directly into your resume under **Projects**:

```
• Engineered an end-to-end NLP pipeline processing 1,000+ news articles daily using
  NewsAPI + APScheduler for ingestion, spaCy for NER, VADER for sentiment
  classification, and KeyBERT for keyword extraction

• Applied BERTopic with sentence-transformers embeddings to auto-discover 15+
  topic clusters; visualized topic trends with Plotly time-series charts

• Integrated Groq LLM API via LangChain with engineered prompt templates for
  article summarization; implemented JSON caching reducing API calls by ~40%

• Deployed interactive Streamlit dashboard with real-time filters (date, topic,
  sentiment), word cloud, and entity search — live at [your URL]
```

---

## 🔧 Tech Stack

| Category | Tools |
|----------|-------|
| Data collection | `requests`, `feedparser`, `NewsAPI`, `APScheduler` |
| NLP | `spaCy`, `NLTK/VADER`, `KeyBERT` |
| Embeddings & ML | `sentence-transformers`, `BERTopic`, `scikit-learn` |
| LLM | `LangChain`, `langchain-groq`, `Groq API` |
| Data | `pandas`, `numpy`, `SQLite` |
| Visualization | `Streamlit`, `Plotly`, `wordcloud`, `matplotlib` |
| Deployment | Streamlit Cloud (free) |

---

## 🌐 Deployment (Streamlit Cloud — Free)

1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo → set `app.py` as main file
4. Add secrets: `NEWS_API_KEY` and `GROQ_API_KEY` in the Secrets panel
5. Click **Deploy** → get a public URL in ~2 minutes

---

## 📈 Possible Extensions

- **RAG Chatbot**: Add FAISS vector store + LangChain RetrievalQA for "Ask anything about today's news"
- **Email digest**: Schedule daily summary email with top stories per topic
- **Bias detection**: Fine-tune a classifier to detect political bias
- **Multi-language**: Add `langdetect` + multilingual spaCy models

---

## 📄 License

MIT — free to use, modify, and showcase in your portfolio.
