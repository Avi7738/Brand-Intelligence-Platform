"""
Promotional-content detection — a "70% off" deal listing or a discount-code post is
an ADVERTISEMENT, not organic sentiment about the brand. Counting it as "positive"
(because the tone is upbeat) or "negative" (because a sentiment model reads dense
promo copy as spammy) both corrupt the sentiment numbers. This module flags such
mentions so report.py can exclude them from positive/negative/neutral percentages
and show them in their own "Promotional / Advertising" bucket instead.

Heuristic, not ML — deliberately simple and inspectable: a small set of regex
signals that are strong, low-false-positive indicators of deal/ad copy. Extend
_PROMO_PATTERNS if you see a new recurring ad format slip through.
"""
import re

_PROMO_PATTERNS = [
    r"\b\d{1,3}%\s*off\b",            # "70% off"
    r"\bfree shipping\b",
    r"\bpromo code\b",
    r"\bcoupon code\b",
    r"\bdiscount code\b",
    r"\buse code\b",
    r"\bdeal(s)?\s*(alert|of the day)?\b.{0,20}\$",   # "deal ... $"
    r"\$\d+(\.\d{2})?\s*(off|down from)\b",
    r"\bdown from \$?\d",
    r"\bwoot!?\b",
    r"\bblack friday\b",
    r"\bcyber monday\b",
    r"\bclearance sale\b",
    r"\blowest price\b",
    r"\blimited time offer\b",
]
_PROMO_RE = re.compile("|".join(_PROMO_PATTERNS), re.IGNORECASE)

# Source domains that are near-exclusively deal-aggregator sites — anything from
# these is treated as promotional regardless of exact wording match above.
_DEAL_DOMAINS = ("dealnews.com", "9to5toys.com", "slickdeals.net", "woot.com")


def is_promotional(text: str, url: str = "") -> bool:
    if url and any(d in url.lower() for d in _DEAL_DOMAINS):
        return True
    if not text:
        return False
    return bool(_PROMO_RE.search(text))


def tag_promotional(mentions: list[dict]) -> list[dict]:
    for m in mentions:
        m["is_promotional"] = is_promotional(m.get("text", ""), m.get("url", ""))
    return mentions
