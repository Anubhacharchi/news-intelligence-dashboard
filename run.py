#!/usr/bin/env python3
"""
Phase 6 — Setup & Run
One-click script to set up the project and run the full pipeline.

Usage:
    python run.py setup      # Install deps + download models
    python run.py collect    # Fetch articles
    python run.py nlp        # Run NLP pipeline
    python run.py topics     # Run topic modeling
    python run.py summarize  # Summarize articles (needs Groq API key)
    python run.py pipeline   # Run collect → nlp → topics → summarize
    python run.py app        # Launch Streamlit dashboard
    python run.py all        # Setup + pipeline + app
"""

import os
import sys
import subprocess
import shutil


def run(cmd: list, **kwargs) -> int:
    print(f"\n▶  {' '.join(cmd)}")
    result = subprocess.run(cmd, **kwargs)
    return result.returncode


def setup():
    print("\n══ SETUP ════════════════════════════════")

    # Install pip dependencies
    ret = run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    if ret != 0:
        print("⚠️  Some packages failed — continuing anyway")

    # Download spaCy model
    run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])

    # Download NLTK data
    run([sys.executable, "-c",
         "import nltk; nltk.download('vader_lexicon'); nltk.download('stopwords')"])

    # Create .env if missing
    if not os.path.exists(".env"):
        shutil.copy(".env.example", ".env")
        print("\n✅  Created .env — please add your API keys")
    else:
        print("\n✅  .env already exists")

    # Create data dir
    os.makedirs("data/models", exist_ok=True)
    print("✅  Setup complete!")


def collect():
    print("\n══ COLLECT ══════════════════════════════")
    run([sys.executable, "src/collector.py"])


def nlp():
    print("\n══ NLP PIPELINE ════════════════════════")
    run([sys.executable, "src/nlp_pipeline.py"])


def topics():
    print("\n══ TOPIC MODELING ══════════════════════")
    run([sys.executable, "src/topic_model.py"])


def summarize():
    print("\n══ SUMMARIZATION ═══════════════════════")
    run([sys.executable, "src/summarizer.py"])


def pipeline():
    collect()
    nlp()
    topics()
    summarize()


def app():
    print("\n══ LAUNCHING DASHBOARD ══════════════════")
    print("Opening at http://localhost:8501")
    run(["streamlit", "run", "app.py",
         "--server.headless", "true",
         "--browser.gatherUsageStats", "false"])


COMMANDS = {
    "setup": setup,
    "collect": collect,
    "nlp": nlp,
    "topics": topics,
    "summarize": summarize,
    "pipeline": pipeline,
    "app": app,
    "all": lambda: (setup(), pipeline(), app()),
}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "app"
    if cmd not in COMMANDS:
        print(f"Unknown command '{cmd}'. Options: {', '.join(COMMANDS)}")
        sys.exit(1)
    COMMANDS[cmd]()
