"""
Finnhub source — company-specific news, free tier via https://finnhub.io
Note: Finnhub's company-news endpoint expects a stock ticker symbol (e.g. "NKE" for Nike),
not a free-text brand name. If no ticker is configured for the brand, this source is skipped.
"""
from datetime import datetime, timezone, timedelta
import requests
import config

BASE_URL = "https://finnhub.io/api/v1/company-news"


def fetch(brand: str, ticker: str = None, days_back: int = 14, limit: int = 30) -> list[dict]:
    if not config.FINNHUB_API_KEY:
        print("[finnhub] Skipping — FINNHUB_API_KEY not set in .env")
        return []

    ticker = ticker or config.BRAND_TICKER_MAP.get(brand.lower())
    if not ticker:
        print(f"[finnhub] Skipping — no ticker mapped for '{brand}'. "
              f"Add it to BRAND_TICKER_MAP in config.py, e.g. {{'nike': 'NKE'}}")
        return []

    today = datetime.now(timezone.utc).date()
    from_date = (today - timedelta(days=days_back)).isoformat()
    to_date = today.isoformat()

    params = {
        "symbol": ticker,
        "from": from_date,
        "to": to_date,
        "token": config.FINNHUB_API_KEY,
    }

    try:
        resp = requests.get(BASE_URL, params=params, timeout=15)
        resp.raise_for_status()
        articles = resp.json()
    except Exception as e:
        print(f"[finnhub] error: {e}")
        return []

    now = datetime.now(timezone.utc).isoformat()
    results = []
    for article in articles[:limit]:
        text = article.get("headline", "")
        if article.get("summary"):
            text += "\n" + article["summary"]
        published = None
        if article.get("datetime"):
            published = datetime.fromtimestamp(article["datetime"], tz=timezone.utc).isoformat()

        results.append({
            "brand": brand,
            "source": "finnhub",
            "text": text,
            "url": article.get("url"),
            "author": article.get("source", "unknown"),
            "sentiment_label": None,
            "sentiment_score": None,
            "fetched_at": now,
            "published_at": published,
        })

    print(f"[finnhub] fetched {len(results)} mentions for '{brand}' (ticker: {ticker})")
    return results
