"""
Brand Health Score — a single 0-100 number combining the four things that actually
matter for "is this brand's public standing good or bad right now":

  1. Sentiment quality   (40%) — weighted positive-vs-negative balance, not raw %
  2. Share of Voice       (25%) — how much of the conversation you own vs competitors
  3. Mention momentum     (20%) — is volume growing or shrinking week-over-week
  4. Crisis risk          (15%) — inverse of anomaly severity (z-score/EWMA breach)

Each sub-score is 0-100, then combined with the weights above. This is the number
that goes at the top of the case study and the dashboard — everything else is the
detail supporting it.

The weights and formula are intentionally simple/transparent (documented here) so
they're defensible in an interview or a stakeholder review, rather than a mystery
"AI score".
"""
from collections import defaultdict
from datetime import datetime, timedelta, timezone

WEIGHTS = {"sentiment": 0.40, "sov": 0.25, "momentum": 0.20, "crisis": 0.15}


def _sentiment_subscore(brand_mentions: list[dict]) -> float:
    """0-100. Uses the *signed* sentiment_score average (range -1..1), not just the
    positive/negative mention ratio, so a barely-positive story and a glowing one
    aren't scored identically."""
    scores = [m.get("sentiment_score", 0) or 0 for m in brand_mentions]
    if not scores:
        return 50.0  # neutral default when there's no data yet
    avg = sum(scores) / len(scores)  # -1..1
    return round((avg + 1) / 2 * 100, 1)


def _sov_subscore(share_of_voice: dict, brand: str) -> float:
    total = sum(share_of_voice.values())
    if total == 0:
        return 50.0
    brand_share = share_of_voice.get(brand, 0) / total
    # scale so an even split among N tracked brands = 50, full dominance = 100
    n = max(len(share_of_voice), 1)
    fair_share = 1 / n
    if brand_share >= fair_share:
        # linearly map [fair_share, 1.0] -> [50, 100]
        score = 50 + 50 * (brand_share - fair_share) / (1 - fair_share) if fair_share < 1 else 100
    else:
        score = 50 * (brand_share / fair_share) if fair_share > 0 else 50
    return round(max(0, min(100, score)), 1)


def _momentum_subscore(brand_mentions: list[dict]) -> float:
    """Compares mention volume in the most recent half of the window vs the earlier
    half. Growing conversation = higher score (assuming sentiment isn't the driver of
    the crisis subscore already covering the downside)."""
    if not brand_mentions:
        return 50.0
    dates = sorted(m["fetched_at"][:10] for m in brand_mentions)
    span_start = datetime.fromisoformat(dates[0]).date()
    span_end = datetime.fromisoformat(dates[-1]).date()
    span_days = max((span_end - span_start).days, 1)
    midpoint = span_start + timedelta(days=span_days // 2)

    earlier = sum(1 for d in dates if datetime.fromisoformat(d).date() < midpoint)
    later = sum(1 for d in dates if datetime.fromisoformat(d).date() >= midpoint)

    if earlier == 0 and later == 0:
        return 50.0
    if earlier == 0:
        return 80.0  # brand-new volume appearing, treat as strong positive momentum
    growth = (later - earlier) / earlier  # can be negative
    # clip growth to [-1, +1] (i.e. -100%..+100%) then map to [0,100]
    growth_clipped = max(-1.0, min(1.0, growth))
    return round((growth_clipped + 1) / 2 * 100, 1)


def _crisis_subscore(spike_info: dict) -> float:
    """100 = no crisis signal at all. Degrades based on how far past the threshold
    today's negative count is (z-score-like severity), floored at 0."""
    if not spike_info:
        return 100.0
    if spike_info.get("insufficient_baseline"):
        return 75.0  # unknown risk — not full marks, not penalized either
    if not spike_info.get("is_spike"):
        z = spike_info.get("z_score")
        if z is not None and z > 0:
            # mild elevation even below spike threshold trims a few points
            return round(max(70.0, 100 - z * 10), 1)
        return 100.0
    z = spike_info.get("z_score") or 3.0
    severity_penalty = min(70, max(30, z * 15))
    return round(max(0.0, 100 - severity_penalty), 1)


def compute_health_score(brand: str, brand_mentions: list[dict], share_of_voice: dict,
                          spike_info: dict = None) -> dict:
    sentiment_s = _sentiment_subscore(brand_mentions)
    sov_s = _sov_subscore(share_of_voice, brand)
    momentum_s = _momentum_subscore(brand_mentions)
    crisis_s = _crisis_subscore(spike_info)

    overall = (
        sentiment_s * WEIGHTS["sentiment"]
        + sov_s * WEIGHTS["sov"]
        + momentum_s * WEIGHTS["momentum"]
        + crisis_s * WEIGHTS["crisis"]
    )

    if overall >= 75:
        band = "Strong"
    elif overall >= 55:
        band = "Healthy"
    elif overall >= 40:
        band = "At Risk"
    else:
        band = "Critical"

    # Explicit calculation trace — this is what actually gets shown in the report so
    # the final number is never just asserted, it's traceable to the four inputs.
    sentiment_term = round(sentiment_s * WEIGHTS["sentiment"], 1)
    sov_term = round(sov_s * WEIGHTS["sov"], 1)
    momentum_term = round(momentum_s * WEIGHTS["momentum"], 1)
    crisis_term = round(crisis_s * WEIGHTS["crisis"], 1)
    calculation_trace = (
        f"({sentiment_s} × {WEIGHTS['sentiment']}) + ({sov_s} × {WEIGHTS['sov']}) + "
        f"({momentum_s} × {WEIGHTS['momentum']}) + ({crisis_s} × {WEIGHTS['crisis']}) "
        f"= {sentiment_term} + {sov_term} + {momentum_term} + {crisis_term} = {round(overall, 1)}"
    )

    return {
        "overall": round(overall, 1),
        "band": band,
        "calculation_trace": calculation_trace,
        "component_terms": {
            "sentiment": sentiment_term,
            "share_of_voice": sov_term,
            "momentum": momentum_term,
            "crisis_risk": crisis_term,
        },
        "components": {
            "sentiment": sentiment_s,
            "share_of_voice": sov_s,
            "momentum": momentum_s,
            "crisis_risk": crisis_s,

        },
        "weights": WEIGHTS,
    }
