"""
Topic modeling — surfaces WHAT people are actually discussing, not just how they
feel about it. Two engines, selected via config.TOPIC_MODEL_ENGINE:

  - "lda"      : scikit-learn LatentDirichletAllocation over a TF-IDF/count matrix.
                 Fast, deterministic-ish, no extra downloads — good default.
  - "bertopic" : BERTopic (sentence-transformer embeddings + UMAP + HDBSCAN + c-TF-IDF).
                 Better topic coherence and auto-picks the number of topics, but needs
                 `pip install bertopic umap-learn hdbscan sentence-transformers`.
                 Falls back to LDA automatically if bertopic isn't installed.

Each mention gets a `topic_id` and the run returns a summary of each topic's top
keywords + example mentions, which feeds directly into the case study's themed
recommendations.
"""
from collections import defaultdict
import re
import config

# --- Human-readable theme labeling ------------------------------------------------
# Raw LDA keyword lists ("brand, market, stock, adidas, cup") mean nothing to a
# business stakeholder. This maps common keyword clusters to a short business-
# readable label. It's intentionally simple/rule-based (transparent, no extra
# model) rather than trying to auto-generate a label with another LLM call —
# every label is traceable to which keywords triggered it.
_THEME_RULES = [
    # (label, {keywords that trigger this label if >=1 appears in the topic's top words})
    ("Financial Outlook", {"stock", "shares", "earnings", "investors", "dow", "jones",
                            "nasdaq", "index", "rating", "revenue", "profit", "market cap"}),
    ("Store Closures", {"closed", "closing", "store", "stores", "closure", "shut"}),
    ("Retail Discounts", {"sale", "deal", "off", "discount", "coupon",
                           "promo", "code", "shipping", "price"}),
    ("Sporting Events & Sponsorships", {"world", "cup", "olympics", "olympic", "nba",
                                        "team", "athlete", "sponsor", "league"}),
    ("Product Launches", {"air", "max", "sneaker", "shoe", "shoes", "collection",
                           "release", "drop", "signature", "colorway", "launch", "launches"}),
    ("Executive & Leadership News", {"ceo", "executive", "leadership", "resign",
                                      "appoint", "director"}),
    ("Customer Experience", {"service", "complaint", "return", "quality", "defective",
                              "support", "delivery"}),
    ("Fashion Marketing", {"fashion", "marketing", "campaign", "ad", "ads",
                            "advertising", "influencer", "style", "collab"}),
]

# Words that are technically frequent in a topic's keyword list but make a *terrible*
# label on their own (dates, weekdays, generic connectors, and single-letter/short
# noise) — e.g. the old fallback could produce "June & Goregaon". These are excluded
# specifically from LABEL selection (they're still fine for topic clustering itself).
_LABEL_BLOCKLIST = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "today", "yesterday", "tomorrow",
    "link", "url", "click", "read", "more", "via", "amp", "said", "says", "get",
    "new", "one", "also", "just", "like", "will", "co",
}


def label_topic(keywords: list[str], known_orgs: dict = None) -> str:
    """Rule-based label for a topic's top keywords. Scores every rule by how many
    of its trigger words appear in the topic's keywords and picks the strongest
    match. Also checks for two dynamic cases before falling back to a generic
    Title-Case phrase: a competitor/brand name in the keywords ("Competition with
    Flipkart"), and an AI/technology-related topic ("AI Seller Onboarding").

    known_orgs: optional {lowercase_name: DisplayName} of the brand + competitors
    being tracked, so a topic dominated by a competitor's name gets a specific,
    useful label instead of a generic one.

    Falls back to a Title Case phrase built from the topic's keywords (skipping
    _LABEL_BLOCKLIST junk like dates/place-connectors) if no rule matches, so the
    label is always at least readable — even for an unanticipated theme.
    """
    kw_set = {k.lower() for k in keywords}

    # Dynamic: a tracked brand/competitor name showing up strongly in a topic's
    # keywords is more specific and more useful than any generic theme label.
    if known_orgs:
        for kw in keywords[:5]:
            low = kw.lower()
            if low in known_orgs:
                return f"Competition with {known_orgs[low]}"

    # Dynamic: AI/technology-flavored topic — combine "AI" with the next most
    # meaningful keyword so "ai, seller, onboarding, portal" becomes something
    # like "AI Seller Onboarding" instead of just "AI & Technology".
    _AI_WORDS = {"ai", "artificial", "intelligence", "chatbot", "automation", "genai", "ml"}
    if kw_set & _AI_WORDS:
        companions = [k.title() for k in keywords if k.lower() not in _AI_WORDS
                      and k.lower() not in _LABEL_BLOCKLIST and len(k) > 2][:2]
        if companions:
            return "AI " + " ".join(companions)
        return "AI & Technology"

    best_label, best_score = None, 0
    for label, trigger_words in _THEME_RULES:
        score = len(kw_set & trigger_words)
        if score > best_score:
            best_label, best_score = label, score
    if best_label:
        return best_label

    # Fallback: pick the first 2 keywords that aren't blocklisted junk (dates,
    # place-connector words, etc.) instead of blindly taking the raw top 2.
    clean_kw = [k.title() for k in keywords if k.lower() not in _LABEL_BLOCKLIST and len(k) > 2]
    if clean_kw:
        return " ".join(clean_kw[:2])
    return "General Discussion"

_STOPWORDS_EXTRA = {
    "http", "https", "www", "com", "amp", "said", "just", "like", "will", "also",
    "one", "get", "new", "said", "co", "rt",
}


def _clean(text: str) -> str:
    text = re.sub(r"http\S+", " ", text or "")
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return text.lower()


def _lda_topics(mentions: list[dict], brand: str, num_topics: int):
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
    from sklearn.decomposition import LatentDirichletAllocation

    texts = [_clean(m.get("text", "")) for m in mentions]
    stopwords = list(ENGLISH_STOP_WORDS.union(_STOPWORDS_EXTRA).union({brand.lower()}))

    vectorizer = CountVectorizer(stop_words=stopwords, min_df=2, max_df=0.9, max_features=2000)
    try:
        dtm = vectorizer.fit_transform(texts)
    except ValueError:
        return [], {}  # not enough vocabulary (too little/too short data)

    if dtm.shape[0] < num_topics or dtm.shape[1] == 0:
        num_topics = max(1, min(num_topics, dtm.shape[0]))
        if dtm.shape[1] == 0:
            return [], {}

    lda = LatentDirichletAllocation(n_components=num_topics, random_state=42, max_iter=15)
    doc_topic = lda.fit_transform(dtm)
    feature_names = vectorizer.get_feature_names_out()

    topic_keywords = {}
    for t_idx, topic in enumerate(lda.components_):
        top_words = [feature_names[i] for i in topic.argsort()[-8:][::-1]]
        topic_keywords[t_idx] = top_words

    assignments = doc_topic.argmax(axis=1)
    return assignments, topic_keywords


def _bertopic_topics(mentions: list[dict], brand: str, num_topics: int):
    try:
        from bertopic import BERTopic
    except ImportError:
        print("[topics] bertopic not installed (`pip install bertopic umap-learn hdbscan "
              "sentence-transformers`) — falling back to LDA.")
        return _lda_topics(mentions, brand, num_topics)

    texts = [m.get("text", "") or "" for m in mentions]
    model = BERTopic(nr_topics=num_topics, verbose=False)
    try:
        assignments, _ = model.fit_transform(texts)
    except Exception as e:
        print(f"[topics] BERTopic failed ({e}); falling back to LDA.")
        return _lda_topics(mentions, brand, num_topics)

    topic_keywords = {}
    for t_idx in set(assignments):
        if t_idx == -1:
            continue  # BERTopic's "outlier" bucket
        words = [w for w, _ in model.get_topic(t_idx)][:8]
        topic_keywords[t_idx] = words
    return assignments, topic_keywords


def extract_topics(mentions: list[dict], brand: str, num_topics: int = None, competitors: list[str] = None) -> dict:
    """
    Returns:
      {
        "engine": "lda" | "bertopic",
        "topics": {topic_id: {"keywords": [...], "count": n, "examples": [mention,...]}},
        "mentions_with_topics": [mention dicts, now carrying 'topic_id' + 'topic_label']
      }
    Mentions with too little text, or if there isn't enough data to model, are
    returned unchanged with topic_id=None.
    """
    num_topics = num_topics or config.NUM_TOPICS
    known_orgs = {c.lower(): c for c in (competitors or [])}
    non_empty = [m for m in mentions if (m.get("text") or "").strip()]
    if len(non_empty) < max(5, num_topics):
        return {"engine": config.TOPIC_MODEL_ENGINE, "topics": {}, "mentions_with_topics": mentions}

    engine = config.TOPIC_MODEL_ENGINE
    if engine == "bertopic":
        assignments, topic_keywords = _bertopic_topics(non_empty, brand, num_topics)
    else:
        assignments, topic_keywords = _lda_topics(non_empty, brand, num_topics)

    if len(topic_keywords) == 0:
        return {"engine": engine, "topics": {}, "mentions_with_topics": mentions}

    topics_summary = defaultdict(lambda: {"keywords": [], "count": 0, "examples": []})
    for m, t_id in zip(non_empty, assignments):
        t_id = int(t_id)
        m["topic_id"] = t_id
        keywords = topic_keywords.get(t_id, [])
        label = label_topic(keywords, known_orgs) if keywords else f"Theme {t_id}"
        m["topic_label"] = label
        summary = topics_summary[t_id]
        summary["keywords"] = keywords
        summary["label"] = label
        summary["count"] += 1
        if len(summary["examples"]) < 3:
            summary["examples"].append(m)

    # Two distinct LDA/BERTopic clusters can independently land on the same
    # rule-based label (e.g. two separate "Executive & Leadership" clusters both
    # becoming "Executive News") — merge those into a single displayed topic so
    # the report never shows the same theme name twice as if they were different.
    merged_by_label = {}
    for t_id, summary in topics_summary.items():
        label = summary["label"]
        if label not in merged_by_label:
            merged_by_label[label] = {
                "keywords": list(summary["keywords"]),
                "count": summary["count"],
                "examples": list(summary["examples"]),
                "label": label,
            }
        else:
            existing = merged_by_label[label]
            existing["count"] += summary["count"]
            for kw in summary["keywords"]:
                if kw not in existing["keywords"]:
                    existing["keywords"].append(kw)
            for ex in summary["examples"]:
                if len(existing["examples"]) < 3:
                    existing["examples"].append(ex)
    merged_topics = {i: t for i, t in enumerate(merged_by_label.values())}

    return {
        "engine": engine,
        "topics": merged_topics,
        "mentions_with_topics": mentions,  # non_empty items were mutated in place
    }
