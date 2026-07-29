"""
GNews source — Google News aggregator, free tier (~100 req/day) via https://gnews.io
Acts as a backup/supplement to NewsData.io.
"""
from datetime import datetime, timezone
import requests
import config

BASE_URL = "https://gnews.io/api/v4/search"


def fetch(brand: str, limit: int = 20) -> list[dict]:
    if not config.GNEWS_API_KEY:
        print("[gnews] Skipping — GNEWS_API_KEY not set in .env")
        return []

    params = {
        "q": brand,
        "lang": "en",
        "max": min(limit, 10),  # free tier caps at 10 per request
        "apikey": config.GNEWS_API_KEY,
    }

    try:
        resp = requests.get(BASE_URL, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"[gnews] error: {e}")
        return []

    now = datetime.now(timezone.utc).isoformat()
    results = []
    for article in data.get("articles", [])[:limit]:
        text = article.get("title", "")
        if article.get("description"):
            text += "\n" + article["description"]
        results.append({
            "brand": brand,
            "source": "gnews",
            "text": text,
            "url": article.get("url"),
            "author": (article.get("source") or {}).get("name", "unknown"),
            "sentiment_label": None,
            "sentiment_score": None,
            "fetched_at": now,
            "published_at": article.get("publishedAt"),
        })

    print(f"[gnews] fetched {len(results)} mentions for '{brand}'")
    return results
