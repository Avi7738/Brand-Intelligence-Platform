"""
News source — NewsData.io free tier (~200 requests/day).
Sign up free at https://newsdata.io
"""
from datetime import datetime, timezone
import requests
import config

BASE_URL = "https://newsdata.io/api/1/news"


def fetch(brand: str, limit: int = 30) -> list[dict]:
    if not config.NEWSDATA_API_KEY:
        print("[news] Skipping — NEWSDATA_API_KEY not set in .env")
        return []

    params = {
        "apikey": config.NEWSDATA_API_KEY,
        "q": brand,
        "language": "en",
    }

    try:
        resp = requests.get(BASE_URL, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"[news] error: {e}")
        return []

    now = datetime.now(timezone.utc).isoformat()
    results = []
    for article in data.get("results", [])[:limit]:
        text = article.get("title", "")
        if article.get("description"):
            text += "\n" + article["description"]
        results.append({
            "brand": brand,
            "source": "news",
            "text": text,
            "url": article.get("link"),
            "author": article.get("source_id", "unknown"),
            "sentiment_label": None,
            "sentiment_score": None,
            "fetched_at": now,
            "published_at": article.get("pubDate"),
        })

    print(f"[news] fetched {len(results)} mentions for '{brand}'")
    return results
