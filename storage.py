"""
Storage layer — MongoDB (local, free). View your data visually in MongoDB Compass
by connecting to the same URI as MONGO_URI in .env (default: mongodb://localhost:27017/).

Database: brand_intel (configurable via MONGO_DB_NAME)
Collections (configurable via .env if you named yours differently in Compass):
  - mentions     (MONGO_MENTIONS_COLLECTION)  one document per collected mention
  - alerts_log   (MONGO_ALERTS_COLLECTION)    one document per crisis alert that was triggered
"""
from datetime import datetime, timedelta, timezone
from pymongo import MongoClient, ASCENDING
from pymongo.errors import DuplicateKeyError
import config

_client = None


def get_client() -> MongoClient:
    global _client
    if _client is None:
        _client = MongoClient(config.MONGO_URI)
    return _client


def get_db():
    return get_client()[config.MONGO_DB_NAME]


def _mentions_col():
    return get_db()[config.MONGO_MENTIONS_COLLECTION]


def _alerts_col():
    return get_db()[config.MONGO_ALERTS_COLLECTION]


def init_db():
    """Creates a unique index so re-running the pipeline doesn't create duplicate mentions."""
    _mentions_col().create_index(
        [("brand", ASCENDING), ("source", ASCENDING), ("url", ASCENDING), ("text", ASCENDING)],
        unique=True,
        name="unique_mention",
    )
    _alerts_col().create_index([("brand", ASCENDING), ("triggered_at", ASCENDING)])


def insert_mentions(rows: list[dict]) -> int:
    """Inserts mentions, skipping ones that already exist (same brand+source+url+text)."""
    if not rows:
        return 0
    col = _mentions_col()
    inserted = 0
    for row in rows:
        try:
            col.insert_one(dict(row))
            inserted += 1
        except DuplicateKeyError:
            continue
    return inserted


def fetch_mentions(brand: str, days: int = 30) -> list[dict]:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    cursor = _mentions_col().find(
        {"brand": brand, "fetched_at": {"$gte": cutoff}}
    ).sort("fetched_at", -1)
    results = []
    for doc in cursor:
        doc["_id"] = str(doc["_id"])  # make JSON/UI friendly
        results.append(doc)
    return results


def log_alert(brand, negative_count, baseline_mean, baseline_std, message):
    _alerts_col().insert_one({
        "brand": brand,
        "triggered_at": datetime.now(timezone.utc).isoformat(),
        "negative_count": negative_count,
        "baseline_mean": baseline_mean,
        "baseline_std": baseline_std,
        "message": message,
    })
