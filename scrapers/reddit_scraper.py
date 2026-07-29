"""
Reddit source — fully free via PRAW using Reddit's official API.
Get credentials at https://www.reddit.com/prefs/apps (choose "script" type).
"""
from datetime import datetime, timezone
import praw
import config


def fetch(brand: str, limit: int = 50) -> list[dict]:
    if not (config.REDDIT_CLIENT_ID and config.REDDIT_CLIENT_SECRET):
        print("[reddit] Skipping — REDDIT_CLIENT_ID / SECRET not set in .env")
        return []

    reddit = praw.Reddit(
        client_id=config.REDDIT_CLIENT_ID,
        client_secret=config.REDDIT_CLIENT_SECRET,
        user_agent=config.REDDIT_USER_AGENT,
    )

    results = []
    now = datetime.now(timezone.utc).isoformat()

    for submission in reddit.subreddit("all").search(brand, sort="new", limit=limit):
        results.append({
            "brand": brand,
            "source": "reddit",
            "text": submission.title + ("\n" + submission.selftext if submission.selftext else ""),
            "url": f"https://reddit.com{submission.permalink}",
            "author": str(submission.author) if submission.author else "unknown",
            "sentiment_label": None,
            "sentiment_score": None,
            "fetched_at": now,
            "published_at": datetime.fromtimestamp(submission.created_utc, tz=timezone.utc).isoformat(),
        })

    print(f"[reddit] fetched {len(results)} mentions for '{brand}'")
    return results
