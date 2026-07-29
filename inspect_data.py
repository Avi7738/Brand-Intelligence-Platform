"""
Quick data-quality check — run this anytime to inspect what's actually in MongoDB.
Usage:
    python inspect_data.py --brand "Nike"
"""
import argparse
from storage import _mentions_col
import config


def inspect(brand: str, limit: int = 15):
    print(f"\n{'='*60}\nSOURCE BREAKDOWN for '{brand}'\n{'='*60}")
    pipeline = [{"$match": {"brand": brand}}, {"$group": {"_id": "$source", "cnt": {"$sum": 1}}}]
    rows = list(_mentions_col().aggregate(pipeline))
    if not rows:
        print(f"No data found for '{brand}' at all. Did you run run_pipeline.py first?")
        return
    for r in rows:
        print(f"  {r['_id']:12s} -> {r['cnt']} mentions")

    print(f"\n{'='*60}\nSENTIMENT DISTRIBUTION\n{'='*60}")
    pipeline = [{"$match": {"brand": brand}}, {"$group": {"_id": "$sentiment_label", "cnt": {"$sum": 1}}}]
    for r in _mentions_col().aggregate(pipeline):
        print(f"  {str(r['_id']):10s} -> {r['cnt']}")

    print(f"\n{'='*60}\nDATA QUALITY FLAGS\n{'='*60}")
    empty_text = _mentions_col().count_documents({"brand": brand, "$or": [{"text": None}, {"text": ""}]})
    missing_url = _mentions_col().count_documents({"brand": brand, "$or": [{"url": None}, {"url": ""}]})
    null_sentiment = _mentions_col().count_documents({"brand": brand, "sentiment_label": None})
    print(f"  Empty text rows:      {empty_text}")
    print(f"  Missing URL rows:     {missing_url}")
    print(f"  Null sentiment rows:  {null_sentiment}")
    if empty_text == 0 and missing_url == 0 and null_sentiment == 0:
        print("  No data quality issues found.")

    print(f"\n{'='*60}\nSAMPLE MENTIONS (verify these manually - click the URLs)\n{'='*60}")
    cursor = _mentions_col().find({"brand": brand}).sort("fetched_at", -1).limit(limit)
    for i, r in enumerate(cursor, 1):
        text_preview = (r["text"][:120] + "...") if len(r["text"]) > 120 else r["text"]
        score = r.get("sentiment_score")
        score_str = f"{score:.2f}" if isinstance(score, (int, float)) else "N/A"
        print(f"\n[{i}] source={r['source']} | sentiment={r['sentiment_label']} ({score_str})")
        print(f"    text: {text_preview}")
        print(f"    url:  {r['url']}")

    print(f"\n{'='*60}\nOpen MongoDB Compass and connect to your MONGO_URI to browse this")
    print(f"data visually: database '{config.MONGO_DB_NAME}' -> collection '{config.MONGO_MENTIONS_COLLECTION}'\n{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--brand", required=True)
    parser.add_argument("--limit", type=int, default=15, help="how many sample rows to print")
    args = parser.parse_args()
    inspect(args.brand, args.limit)
