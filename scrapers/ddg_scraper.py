"""
DuckDuckGo web search source — supplementary mentions from blogs/forums.
Fully free, no API key needed. Uses the `duckduckgo-search` library.
"""
from datetime import datetime, timezone
from duckduckgo_search import DDGS


def fetch(brand: str, limit: int = 20) -> list[dict]:
    now = datetime.now(timezone.utc).isoformat()
    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(brand, max_results=limit):
                results.append({
                    "brand": brand,
                    "source": "duckduckgo",
                    "text": (r.get("title", "") + "\n" + r.get("body", "")).strip(),
                    "url": r.get("href"),
                    "author": "unknown",
                    "sentiment_label": None,
                    "sentiment_score": None,
                    "fetched_at": now,
                    "published_at": None,
                })
    except Exception as e:
        print(f"[duckduckgo] error: {e}")
        return []

    print(f"[duckduckgo] fetched {len(results)} mentions for '{brand}'")
    return results
