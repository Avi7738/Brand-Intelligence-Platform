"""
Central config — reads all secrets from environment variables.
Copy `.env.example` to `.env` and fill in your free API keys before running.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ---- Reddit (https://www.reddit.com/prefs/apps -> create "script" app, free) ----
REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT = os.getenv("REDDIT_USER_AGENT", "brand-intel-script/1.0")

# ---- NewsData.io (https://newsdata.io -> free tier ~200 req/day) ----
NEWSDATA_API_KEY = os.getenv("NEWSDATA_API_KEY", "")

# ---- YouTube Data API v3 (Google Cloud Console -> free 10k units/day) ----
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")

# ---- Bluesky (AT Protocol, fully free, use an App Password, not your main password) ----
BLUESKY_HANDLE = os.getenv("BLUESKY_HANDLE", "")
BLUESKY_APP_PASSWORD = os.getenv("BLUESKY_APP_PASSWORD", "")

# ---- Finnhub (https://finnhub.io -> company-specific news, free tier) ----
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "")
# Finnhub needs a stock ticker, not a brand name. Map brand -> ticker here (lowercase keys).
BRAND_TICKER_MAP = {
    "nike": "NKE",
    "adidas": "ADDYY",
    "puma": "PUMSY",
    "apple": "AAPL",
    "google": "GOOGL",
    "microsoft": "MSFT",
    "amazon": "AMZN",
    "tesla": "TSLA",
    "starbucks": "SBUX",
    "mcdonalds": "MCD",
    # add more brand:ticker pairs as needed
}

# ---- GNews (https://gnews.io -> free tier ~100 req/day, backup news source) ----
GNEWS_API_KEY = os.getenv("GNEWS_API_KEY", "")

# ---- Email alerts (use Gmail App Password, not your real password) ----
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
ALERT_RECIPIENTS = [e.strip() for e in os.getenv("ALERT_RECIPIENTS", "").split(",") if e.strip()]

# ---- Anomaly detection sensitivity ----
# If today's negative-mention count exceeds (baseline_mean + SPIKE_STD_MULTIPLIER * baseline_std), trigger alert
SPIKE_STD_MULTIPLIER = float(os.getenv("SPIKE_STD_MULTIPLIER", "2.0"))
# Rolling baseline window — 30 days gives a statistically stable mean/std instead of
# reacting to single-day noise. Falls back gracefully if fewer days exist yet.
BASELINE_WINDOW_DAYS = int(os.getenv("BASELINE_WINDOW_DAYS", "30"))
# Minimum distinct PRIOR days of data required before a spike can be flagged at all —
# prevents false "CRISIS SPIKE" alerts on day one when there's no real baseline yet.
MIN_BASELINE_DAYS = int(os.getenv("MIN_BASELINE_DAYS", "2"))
# Which anomaly method to use: "zscore" (rolling z-score, robust default),
# "ewma" (exponentially weighted moving average + control limits, reacts faster to
# recent trend shifts), or "combined" (flags if EITHER method fires — most sensitive).
ANOMALY_METHOD = os.getenv("ANOMALY_METHOD", "combined")
# EWMA smoothing factor (0 < alpha <= 1). Lower alpha = smoother/slower-reacting baseline.
EWMA_ALPHA = float(os.getenv("EWMA_ALPHA", "0.3"))
# EWMA control-limit multiplier (like std_multiplier but for the EWMA control chart)
EWMA_L = float(os.getenv("EWMA_L", "2.7"))

# ---- Sentiment model selection ----
# "transformer" uses RoBERTa (social/general text) + FinBERT (news/finance text) via
# HuggingFace transformers — much more accurate than a lexicon model, especially on
# sarcasm, negation, and financial phrasing. "vader" keeps the old lightweight/offline
# behavior (useful if torch/transformers aren't installed, or on constrained hardware).
SENTIMENT_ENGINE = os.getenv("SENTIMENT_ENGINE", "transformer")
ROBERTA_MODEL = os.getenv("ROBERTA_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest")
FINBERT_MODEL = os.getenv("FINBERT_MODEL", "ProsusAI/finbert")
# Sources routed to FinBERT (financial/news phrasing) vs RoBERTa (everything else, social/informal)
FINBERT_SOURCES = {"news", "finnhub", "gnews"}

# ---- Source-weighted sentiment ----
# Weight each source's contribution to the overall sentiment score by how much you'd
# trust it (e.g. a wire-service news mention should count for more than one DuckDuckGo
# forum hit). Used in report.compute_stats() for the "weighted_sentiment_score" metric.
SOURCE_TRUST_WEIGHTS = {
    "news": 1.5,
    "finnhub": 1.5,
    "gnews": 1.3,
    "reddit": 1.0,
    "youtube": 0.9,
    "bluesky": 0.9,
    "ddg": 0.7,
}
DEFAULT_SOURCE_WEIGHT = 1.0

# ---- Deduplication ----
# Cosine-similarity threshold (TF-IDF, char n-grams) above which two mentions from the
# same brand are considered syndicated duplicates and collapsed into one.
DEDUP_SIMILARITY_THRESHOLD = float(os.getenv("DEDUP_SIMILARITY_THRESHOLD", "0.78"))

# ---- Topic modeling ----
# "lda" uses scikit-learn's LatentDirichletAllocation (fast, no extra downloads).
# "bertopic" uses BERTopic (better topic coherence, needs bertopic+umap+hdbscan installed).
TOPIC_MODEL_ENGINE = os.getenv("TOPIC_MODEL_ENGINE", "lda")
NUM_TOPICS = int(os.getenv("NUM_TOPICS", "5"))

# ---- NER ----
SPACY_MODEL = os.getenv("SPACY_MODEL", "en_core_web_sm")

# ---- MongoDB (local, free — use MongoDB Compass to view the data visually) ----
# Install MongoDB Community Server + Compass from https://www.mongodb.com/try/download/community
# Default connects to a local MongoDB instance; no cloud account needed.
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "brand_intel")
# Collection names — change these in .env if you created collections with different names in Compass
MONGO_MENTIONS_COLLECTION = os.getenv("MONGO_MENTIONS_COLLECTION", "mentions")
MONGO_ALERTS_COLLECTION = os.getenv("MONGO_ALERTS_COLLECTION", "alerts_log")
