"""
YouTube source — Data API v3, free quota (10,000 units/day) via Google Cloud Console.
Finds recent videos mentioning the brand, then pulls top-level comments.
"""
from datetime import datetime, timezone
import requests
import config

SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"


def fetch(brand: str, max_videos: int = 5, max_comments_per_video: int = 20) -> list[dict]:
    if not config.YOUTUBE_API_KEY:
        print("[youtube] Skipping — YOUTUBE_API_KEY not set in .env")
        return []

    try:
        search_resp = requests.get(SEARCH_URL, params={
            "key": config.YOUTUBE_API_KEY,
            "q": brand,
            "part": "id",
            "type": "video",
            "order": "date",
            "maxResults": max_videos,
        }, timeout=15)
        search_resp.raise_for_status()
        video_ids = [item["id"]["videoId"] for item in search_resp.json().get("items", [])]
    except Exception as e:
        print(f"[youtube] search error: {e}")
        return []

    now = datetime.now(timezone.utc).isoformat()
    results = []

    for vid in video_ids:
        try:
            resp = requests.get(COMMENTS_URL, params={
                "key": config.YOUTUBE_API_KEY,
                "part": "snippet",
                "videoId": vid,
                "maxResults": max_comments_per_video,
                "order": "relevance",
                "textFormat": "plainText",
            }, timeout=15)
            resp.raise_for_status()
        except Exception as e:
            print(f"[youtube] comments error for {vid}: {e}")
            continue

        for item in resp.json().get("items", []):
            snippet = item["snippet"]["topLevelComment"]["snippet"]
            results.append({
                "brand": brand,
                "source": "youtube",
                "text": snippet["textDisplay"],
                "url": f"https://youtube.com/watch?v={vid}",
                "author": snippet.get("authorDisplayName", "unknown"),
                "sentiment_label": None,
                "sentiment_score": None,
                "fetched_at": now,
                "published_at": snippet.get("publishedAt"),
            })

    print(f"[youtube] fetched {len(results)} mentions for '{brand}'")
    return results
