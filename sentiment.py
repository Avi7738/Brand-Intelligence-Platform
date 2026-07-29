"""
Sentiment scoring — transformer models by default:
  - RoBERTa (cardiffnlp/twitter-roberta-base-sentiment-latest) for social/informal text
    (Reddit, YouTube comments, Bluesky, DuckDuckGo results)
  - FinBERT (ProsusAI/finbert) for financial/news phrasing (news, GNews, Finnhub)
    — FinBERT is trained on financial text and is noticeably better than a generic
    model at not flagging routine financial language ("shares fell", "profit warning")
    as generically "negative" when it's actually neutral factual reporting.

Falls back to VADER (lexicon-based, offline, no download) if SENTIMENT_ENGINE=vader
in .env, or automatically if transformers/torch aren't installed — so the pipeline
still runs on constrained machines, just with lower accuracy.

Why not just one model for everything: short informal social posts (sarcasm, slang,
emoji-adjacent text) and financial news prose have very different distributions —
a single general-purpose model underperforms both compared to routing by source.
"""
import config

_roberta_pipe = None
_finbert_pipe = None
_vader = None
_engine = None  # resolved once, "transformer" or "vader"


def _init_vader():
    global _vader
    if _vader is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
    return _vader


def _init_transformers():
    """Lazily loads both HF pipelines. Returns False (and flips the engine to vader)
    if transformers/torch aren't available or a model fails to download."""
    global _roberta_pipe, _finbert_pipe, _engine
    if _roberta_pipe is not None and _finbert_pipe is not None:
        return True
    try:
        from transformers import pipeline
        print("[sentiment] Loading RoBERTa (social/general text)... this happens once per run.")
        _roberta_pipe = pipeline("sentiment-analysis", model=config.ROBERTA_MODEL, tokenizer=config.ROBERTA_MODEL)
        print("[sentiment] Loading FinBERT (financial/news text)...")
        _finbert_pipe = pipeline("sentiment-analysis", model=config.FINBERT_MODEL, tokenizer=config.FINBERT_MODEL)
        return True
    except Exception as e:
        print(f"[sentiment] Could not load transformer models ({e}); falling back to VADER. "
              f"Run `pip install transformers torch` to enable FinBERT/RoBERTa scoring.")
        _engine = "vader"
        return False


def _resolve_engine():
    global _engine
    if _engine is not None:
        return _engine
    if config.SENTIMENT_ENGINE == "vader":
        _engine = "vader"
    else:
        _engine = "transformer" if _init_transformers() else "vader"
    return _engine


# HF label sets differ per model — normalize both to positive/negative/neutral.
_ROBERTA_LABEL_MAP = {"LABEL_0": "negative", "LABEL_1": "neutral", "LABEL_2": "positive",
                       "negative": "negative", "neutral": "neutral", "positive": "positive"}
_FINBERT_LABEL_MAP = {"positive": "positive", "negative": "negative", "neutral": "neutral"}

_MAX_CHARS = 512  # HF tokenizers truncate anyway; keeps input small/fast


def _score_transformer(text: str, source: str) -> tuple[str, float]:
    snippet = (text or "")[:_MAX_CHARS]
    use_finbert = source in config.FINBERT_SOURCES
    pipe = _finbert_pipe if use_finbert else _roberta_pipe
    label_map = _FINBERT_LABEL_MAP if use_finbert else _ROBERTA_LABEL_MAP
    try:
        result = pipe(snippet)[0]
    except Exception as e:
        print(f"[sentiment] transformer inference failed ({e}); scoring this row with VADER instead.")
        return _score_vader(snippet)
    label = label_map.get(result["label"], "neutral")
    conf = float(result["score"])
    # Represent as a signed compound score in [-1, 1] like VADER's, so downstream
    # code (anomaly detection, "most negative/positive" sorting) works unchanged:
    # positive -> +confidence, negative -> -confidence, neutral -> 0-centered small value.
    if label == "positive":
        compound = conf
    elif label == "negative":
        compound = -conf
    else:
        compound = 0.0
    return label, round(compound, 4)


def _score_vader(text: str) -> tuple[str, float]:
    analyzer = _init_vader()
    compound = analyzer.polarity_scores(text or "")["compound"]
    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"
    return label, compound


def score_text(text: str, source: str = "") -> tuple[str, float]:
    """Returns (label, compound_score) where label is positive/negative/neutral
    and compound_score is a signed float in [-1, 1] (comparable across engines)."""
    engine = _resolve_engine()
    if engine == "transformer":
        return _score_transformer(text, source)
    return _score_vader(text)


def score_mentions(rows: list[dict]) -> list[dict]:
    for row in rows:
        label, score = score_text(row["text"], row.get("source", ""))
        row["sentiment_label"] = label
        row["sentiment_score"] = score
        row["sentiment_engine"] = _resolve_engine()
    return rows
