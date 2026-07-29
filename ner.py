"""
Named Entity Recognition — pulls out the PEOPLE (athletes, executives), ORGANIZATIONS
(sponsors, partner brands, competitors mentioned in passing), and PRODUCTS/campaigns
named inside mentions. This turns "negative sentiment spiked" into "negative sentiment
spiked, and it's mentioning [Product X] and [Executive Y] specifically" — which is what
makes a case study actionable instead of just descriptive.

Uses spaCy's small English pipeline (en_core_web_sm). If it isn't installed, NER is
skipped gracefully (case study still works, just without the entity section).

CLEANING — spaCy's small model is noisy on web/article text (RSS boilerplate,
promo codes, and sometimes labels a competitor brand name as PERSON instead of
ORG). Rather than trust raw model output, this module:
  1. Drops web-chrome / RSS boilerplate ("Permalink", "Add to del.icio.us", "Shown",
     "Read more", etc.) via an explicit blocklist.
  2. Drops single-token junk that's just a common English word, not a real entity.
  3. Cross-checks PERSON entities against the brand + tracked competitor names —
     if spaCy tags "Adidas" as PERSON, that's a model mistake, not a real athlete/
     executive; reclassify it as ORG instead of showing it under "People".
  4. Reclassifies obvious org-shaped PERSON entities (ending in "News", "Team",
     "Inc", "Stores", "Live", etc.) as ORG.

Install once:
    pip install spacy
    python -m spacy download en_core_web_sm
"""
import re
from collections import Counter
import config

_nlp = None
_load_failed = False


def _load_model():
    global _nlp, _load_failed
    if _nlp is not None or _load_failed:
        return _nlp
    try:
        import spacy
        _nlp = spacy.load(config.SPACY_MODEL)
    except Exception as e:
        print(f"[ner] spaCy model '{config.SPACY_MODEL}' not available ({e}). "
              f"Run `pip install spacy && python -m spacy download en_core_web_sm` to enable NER. "
              f"Skipping entity extraction.")
        _load_failed = True
    return _nlp


# Entity types we care about for a brand-intelligence use case.
# PERSON -> athletes/executives, ORG -> sponsors/partners/competitors, PRODUCT -> products/campaigns.
_RELEVANT_LABELS = {"PERSON", "ORG", "PRODUCT", "EVENT", "WORK_OF_ART"}
_LABEL_DISPLAY = {
    "PERSON": "People (athletes, executives, spokespeople)",
    "ORG": "Organizations (sponsors, partners, competitors)",
    "PRODUCT": "Products / campaigns",
    "EVENT": "Events / campaigns",
    "WORK_OF_ART": "Named campaigns / creative works",
}

# --- Cleaning rules --------------------------------------------------------------

# Explicit blocklist: website chrome, RSS-feed boilerplate, generic filler words
# that spaCy occasionally tags as PRODUCT/ORG/WORK_OF_ART. Lowercased match.
_JUNK_EXACT = {
    "permalink", "add to del.icio.us", "del.icio.us", "digg this", "share this",
    "read more", "click here", "subscribe", "sponsored", "sponsored content",
    "shown", "posted by", "comments", "continue reading", "related articles",
    "advertisement", "digiday", "new year'",
}
_JUNK_SUBSTRING = ("del.icio.us", "permalink")

# Org-shaped words — if a PERSON entity contains one of these, it's almost
# certainly a mislabeled organization/publication, not a human being.
_ORG_INDICATOR_WORDS = (
    "news", "team", "inc", "corp", "sports", "live", "store", "stores",
    "sneaker", "media", "network", "group", "brands", "co.", "llc",
    "instamart", "mart", "kart", "cart", "grocery", "express", "delivery",
    "app", "apps", "labs", "tech", "technologies", "digital", "commerce",
)

# Product-shaped words — if an entity mistagged as PERSON/ORG contains one of
# these, it's a product line, not a person's name (e.g. "Air Max", "Reels Pro").
_PRODUCT_INDICATOR_WORDS = (
    "air", "max", "pro", "plus", "edition", "version", "series", "lite",
    "mini", "ultra", "reels", "stories", "go", "x",
)

# Generic buzzwords/tech terms that spaCy frequently mistags as PERSON/ORG/PRODUCT
# but are not real named entities in a brand-intelligence sense (e.g. "AI", "Java",
# "Cloud" showing up under "People" — these are the exact false positives to kill).
_GENERIC_BUZZWORDS = {
    "ai", "ml", "java", "python", "cloud", "app", "apps", "live", "team", "group",
    "stores", "media", "news", "tech", "digital", "online", "retail", "sale",
    "sales", "deal", "deals", "discount", "discounts", "offer", "offers",
    "update", "updates", "review", "reviews", "launch", "launches", "video",
    "shopping", "delivery", "service", "services", "quality", "price", "prices",
}

# A real person's name is Title-Case ASCII/Latin tokens (allowing hyphens/apostrophes),
# e.g. "Shrishti Bisht" or "O'Brien-Smith" — this shape check alone eliminates lowercase
# junk, mixed-language noise (e.g. stray Hindi/Hinglish fragments), and most boilerplate.
_PROPER_NAME_SHAPE_RE = re.compile(r"^[A-Z][a-zA-Z''\-\.]*(?:\s[A-Z][a-zA-Z''\-\.]*)*$")

# Promo-code-shaped tokens: short, all-uppercase, single word, no spaces — these
# are discount codes ("DAYONE"), not named entities. Common legitimate acronyms
# are whitelisted so they don't get dropped.
_ACRONYM_WHITELIST = {
    "NBA", "NFL", "NHL", "MLB", "NCAA", "FIFA", "NASDAQ", "S&P", "CEO", "CFO",
    "IPO", "NKE", "ADS", "PUMA", "USA", "UK", "EU", "AI", "PR",
}
_PROMO_CODE_RE = re.compile(r"^[A-Z]{5,12}$")


def _is_junk(text: str) -> bool:
    low = text.lower().strip()
    if low in _JUNK_EXACT:
        return True
    if any(sub in low for sub in _JUNK_SUBSTRING):
        return True
    if len(text) < 2:
        return True
    # Doesn't look like a proper name/entity at all (lowercase junk, mixed-language
    # fragments, stray phrases like "ho rhe") — require Title-Case shape.
    if not _PROPER_NAME_SHAPE_RE.match(text):
        return True
    # Generic buzzword misclassified as a named entity (single token only —
    # multi-word phrases containing these words are usually fine, e.g. "AI Seller Onboarding").
    if len(text.split()) == 1 and low in _GENERIC_BUZZWORDS:
        return True
    return False


def _is_promo_code(text: str) -> bool:
    return bool(_PROMO_CODE_RE.match(text)) and text not in _ACRONYM_WHITELIST


def _looks_like_org(text: str) -> bool:
    low = text.lower()
    return any(w in low for w in _ORG_INDICATOR_WORDS)


def _clean_and_reclassify(text: str, label: str, known_orgs: set) -> tuple[str, str] | None:
    """Returns (cleaned_text, corrected_label), or None if the entity should be dropped."""
    text = text.strip()
    if _is_junk(text):
        return None
    if label in ("PRODUCT", "ORG") and _is_promo_code(text):
        return None

    low = text.lower()
    words = text.split()

    # Known brand/competitor mistagged as PERSON -> it's an ORG, not a person.
    if label == "PERSON" and low in known_orgs:
        return text, "ORG"
    # Org-shaped entity (contains "News", "Instamart", "Mart", etc.) mistagged as
    # PERSON -> reclassify as ORG. Checked regardless of word count, so a 2-word
    # entity like "Swiggy Instamart" gets corrected, not just single tokens.
    if label == "PERSON" and _looks_like_org(text):
        return text, "ORG"
    # A single-word PERSON ("Amul", "Adobe") almost never a real first-name-only
    # mention in this context — real people in news/social text are referred to by
    # full name ("Shrishti Bisht"). Single tokens are far more likely to be a brand
    # or product name spaCy mistagged. Drop rather than risk a wrong "person".
    if label == "PERSON" and len(words) == 1:
        return None

    # A PRODUCT-tagged entity that's shaped exactly like a person's name (2-3
    # Title-Case words, no product-line indicator word like "Air"/"Max"/"Pro")
    # is more likely a mistagged human name (e.g. "Nandita Sinha" showing up
    # under Products) — reclassify to PERSON instead of leaving it as a product.
    if label == "PRODUCT" and 2 <= len(words) <= 3 and not any(w.lower() in _PRODUCT_INDICATOR_WORDS for w in words) \
            and not _looks_like_org(text) and low not in known_orgs:
        return text, "PERSON"

    return text, label


def extract_entities(mentions: list[dict], brand: str, competitors: list[str] = None, max_docs: int = 500) -> dict:
    """
    Returns:
      {
        "available": bool,
        "by_type": {"PERSON": [(text, count), ...], "ORG": [...], ...},
        "top_overall": [(entity_text, count), ...],
        "label_display": {...}
      }
    Also mutates each mention in-place, adding `entities`: [{"text":..., "label":...}, ...]
    """
    nlp = _load_model()
    if nlp is None:
        return {"available": False, "by_type": {}, "top_overall": []}

    by_type = {label: Counter() for label in _RELEVANT_LABELS}
    brand_lower = brand.lower()
    known_orgs = {brand_lower} | {c.lower() for c in (competitors or [])}

    docs = mentions[:max_docs]
    texts = [(m.get("text") or "")[:1000] for m in docs]
    for m, doc in zip(docs, nlp.pipe(texts, batch_size=32)):
        ents = []
        for ent in doc.ents:
            if ent.label_ not in _RELEVANT_LABELS:
                continue
            clean = ent.text.strip()
            if not clean or clean.lower() == brand_lower:
                continue
            result = _clean_and_reclassify(clean, ent.label_, known_orgs)
            if result is None:
                continue
            clean, corrected_label = result
            ents.append({"text": clean, "label": corrected_label})
            by_type[corrected_label][clean] += 1
        m["entities"] = ents

    overall = Counter()
    for counter in by_type.values():
        overall.update(counter)

    return {
        "available": True,
        "by_type": {k: v.most_common(10) for k, v in by_type.items() if v},
        "top_overall": overall.most_common(15),
        "label_display": _LABEL_DISPLAY,
    }
