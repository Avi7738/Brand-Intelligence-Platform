"""
Deduplication — collapses syndicated/near-duplicate articles before they inflate
mention counts. A single AP/Reuters story often gets republished verbatim (or with
minor edits) by dozens of outlets; counting each copy as a separate "mention"
overstates share-of-voice and skews sentiment toward whatever that one story said.

Method: TF-IDF over character n-grams (robust to small wording tweaks/headline
truncation) + pairwise cosine similarity. Two mentions from the same brand whose
similarity exceeds config.DEDUP_SIMILARITY_THRESHOLD are considered duplicates;
we keep the one with the richest text (usually the original, longer article) and
record the rest as "duplicate_of" so nothing is silently lost — you can still see
how many outlets ran it.

Only within-brand, within-source-family dedup is applied (a Reddit post and a news
article about the same event are NOT duplicates — they're different discourse).
"""
from collections import defaultdict

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False

import config


def _dedup_group(mentions: list[dict], threshold: float) -> tuple[list[dict], int]:
    """Dedupes one homogeneous group (same brand + same source). Returns (kept, num_removed)."""
    if len(mentions) < 2:
        return mentions, 0

    texts = [m.get("text", "") or "" for m in mentions]
    if not _SKLEARN_AVAILABLE:
        # Fallback: exact-text dedup only (no fuzzy matching) if scikit-learn isn't installed.
        seen = {}
        kept = []
        removed = 0
        for m, t in zip(mentions, texts):
            key = t.strip().lower()
            if key and key in seen:
                removed += 1
                continue
            seen[key] = True
            kept.append(m)
        return kept, removed

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    try:
        tfidf = vectorizer.fit_transform(texts)
    except ValueError:
        return mentions, 0  # all-empty texts, nothing to compare

    sim_matrix = cosine_similarity(tfidf)
    n = len(mentions)
    # sort by text length descending so the "original" (fuller) article is kept as representative
    order = sorted(range(n), key=lambda i: -len(texts[i]))
    is_duplicate = [False] * n
    duplicate_of = [None] * n
    synd_count = defaultdict(int)  # how many syndicated copies each kept article absorbed

    for rank, i in enumerate(order):
        if is_duplicate[i]:
            continue
        for j in order[rank + 1:]:
            if is_duplicate[j]:
                continue
            if sim_matrix[i][j] >= threshold:
                is_duplicate[j] = True
                duplicate_of[j] = i
                synd_count[i] += 1

    kept = []
    removed = 0
    for i, m in enumerate(mentions):
        if is_duplicate[i]:
            removed += 1
            continue
        if synd_count[i] > 0:
            m = dict(m)
            m["syndicated_copies"] = synd_count[i]
        kept.append(m)
    return kept, removed


def deduplicate(mentions: list[dict], threshold: float = None) -> list[dict]:
    """Dedupes within each (brand, source) group. Returns the deduplicated list.
    Adds `syndicated_copies` to any kept mention that absorbed near-duplicates,
    so the case study / dashboard can still show "also republished by N outlets"."""
    threshold = threshold if threshold is not None else config.DEDUP_SIMILARITY_THRESHOLD

    groups = defaultdict(list)
    for m in mentions:
        groups[(m.get("brand"), m.get("source"))].append(m)

    kept_all = []
    total_removed = 0
    for (brand, source), group in groups.items():
        kept, removed = _dedup_group(group, threshold)
        kept_all.extend(kept)
        total_removed += removed

    if total_removed:
        print(f"[dedup] removed {total_removed} syndicated/near-duplicate mention(s) "
              f"(similarity >= {threshold})")
    return kept_all


def deduplicate_with_stats(mentions: list[dict], threshold: float = None) -> tuple[list[dict], dict]:
    """Same as deduplicate(), but also returns a funnel summary:
    {"raw": N, "removed": N, "final": N, "threshold": T} — this is what should be
    shown in the report/case study so "Deduplicated" isn't just a claim with no numbers."""
    raw_count = len(mentions)
    kept = deduplicate(mentions, threshold)
    final_count = len(kept)
    return kept, {
        "raw": raw_count,
        "removed": raw_count - final_count,
        "final": final_count,
        "threshold": threshold if threshold is not None else config.DEDUP_SIMILARITY_THRESHOLD,
    }
