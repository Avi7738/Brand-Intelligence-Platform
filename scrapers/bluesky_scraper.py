"""
Bluesky source — AT Protocol, fully free, no approval process.
Uses an app password (not your main password) for auth.
Create one at: Bluesky app -> Settings -> App Passwords
"""
from datetime import datetime, timezone
from atproto import Client
import config


def fetch(brand: str, limit: int = 30) -> list[dict]:
    if not (config.BLUESKY_HANDLE and config.BLUESKY_APP_PASSWORD):
        print("[bluesky] Skipping — BLUESKY_HANDLE / BLUESKY_APP_PASSWORD not set in .env")
        return []

    try:
        client = Client()
        client.login(config.BLUESKY_HANDLE, config.BLUESKY_APP_PASSWORD)
        resp = client.app.bsky.feed.search_posts({"q": brand, "limit": limit})
    except Exception as e:
        print(f"[bluesky] error: {e}")
        return []

    now = datetime.now(timezone.utc).isoformat()
    results = []
    for post in getattr(resp, "posts", []):
        try:
            text = post.record.text
            author = post.author.handle
            uri = post.uri
            created_at = post.record.created_at
            # Build a web-viewable link: bsky.app/profile/<handle>/post/<rkey>
            rkey = uri.split("/")[-1]
            url = f"https://bsky.app/profile/{author}/post/{rkey}"
        except Exception:
            continue

        results.append({
            "brand": brand,
            "source": "bluesky",
            "text": text,
            "url": url,
            "author": author,
            "sentiment_label": None,
            "sentiment_score": None,
            "fetched_at": now,
            "published_at": created_at,
        })

    print(f"[bluesky] fetched {len(results)} mentions for '{brand}'")
    return results
