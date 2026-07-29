"""
Report generator — builds summary stats + matplotlib charts (as PNG bytes)
for embedding in the HTML email report. Mirrors what the Streamlit dashboard shows.
"""
import io
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import matplotlib
matplotlib.use("Agg")  # no display needed, just render to bytes
import matplotlib.pyplot as plt
import config


def _fig_to_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _empty_chart(title: str, message: str = "No data collected yet") -> bytes:
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12, color="#888")
    ax.set_title(title)
    ax.axis("off")
    return _fig_to_bytes(fig)


def top_mentions_by_sentiment(mentions: list[dict], label: str, n: int = 4) -> list[dict]:
    """Returns up to n mentions of a given sentiment, sorted by strongest score (most extreme first).
    Each has 'text', 'source', 'url' so the report can cite exactly where it came from."""
    filtered = [m for m in mentions if m.get("sentiment_label") == label]
    if label == "negative":
        filtered.sort(key=lambda m: m.get("sentiment_score", 0))  # most negative first
    else:
        filtered.sort(key=lambda m: -m.get("sentiment_score", 0))  # most positive first
    return filtered[:n]


def weighted_sentiment_score(mentions: list[dict]) -> float:
    """Source-trust-weighted average sentiment, in [-1, 1]. A wire-service news
    mention (weight 1.5) moves this number more than a DuckDuckGo hit (weight 0.7) —
    see config.SOURCE_TRUST_WEIGHTS. Falls back to a plain average if there's no data."""
    if not mentions:
        return 0.0
    num, den = 0.0, 0.0
    for m in mentions:
        w = config.SOURCE_TRUST_WEIGHTS.get(m.get("source"), config.DEFAULT_SOURCE_WEIGHT)
        num += w * (m.get("sentiment_score", 0) or 0)
        den += w
    return round(num / den, 4) if den else 0.0


def weighted_sentiment_breakdown(mentions: list[dict]) -> list[dict]:
    """Full transparency for the weighted_sentiment_score number: per-source count,
    average raw sentiment, the trust weight applied, and that source's % contribution
    to the final weighted average. This is what should be shown next to any
    'weighted sentiment' figure so the number isn't a black box."""
    if not mentions:
        return []
    by_source = defaultdict(list)
    for m in mentions:
        by_source[m.get("source", "unknown")].append(m.get("sentiment_score", 0) or 0)

    total_weighted = sum(
        config.SOURCE_TRUST_WEIGHTS.get(src, config.DEFAULT_SOURCE_WEIGHT) * sum(scores)
        for src, scores in by_source.items()
    )
    total_weight_units = sum(
        config.SOURCE_TRUST_WEIGHTS.get(src, config.DEFAULT_SOURCE_WEIGHT) * len(scores)
        for src, scores in by_source.items()
    )

    rows = []
    for src, scores in sorted(by_source.items(), key=lambda kv: -len(kv[1])):
        w = config.SOURCE_TRUST_WEIGHTS.get(src, config.DEFAULT_SOURCE_WEIGHT)
        avg = sum(scores) / len(scores)
        weight_units = w * len(scores)
        contribution_pct = round(100 * weight_units / total_weight_units, 1) if total_weight_units else 0
        rows.append({
            "source": src,
            "count": len(scores),
            "avg_sentiment": round(avg, 3),
            "trust_weight": w,
            "contribution_pct": contribution_pct,
        })
    return rows


def split_promotional(mentions: list[dict]) -> tuple[list[dict], list[dict]]:
    """Separates organic mentions from promotional/advertising content (sale posts,
    discount codes, "X% off" listings). Promotional content isn't genuine sentiment
    about the brand — it's an ad — so it's excluded from positive/negative percentages
    and shown as its own category instead of silently inflating "positive" or getting
    misclassified as "negative" by a sentiment model that reads deal copy as spammy/negative."""
    organic, promo = [], []
    for m in mentions:
        (promo if m.get("is_promotional") else organic).append(m)
    return organic, promo


def _mention_growth_pct(mentions: list[dict]):
    """% change in mention volume, earlier half of the window vs later half.
    Returns (None, 0) when there isn't enough distinct-day history to compute a
    meaningful growth number — you cannot measure growth against a period that
    doesn't exist yet, so a single day of data must NOT produce a numeric result
    like +100%. Also returns distinct_days so callers can flag low-confidence
    growth numbers (e.g. a -60% swing computed from only 2 days of data is
    mathematically correct but not a reliable business signal)."""
    if len(mentions) < 4:
        return None, 0
    dates = sorted(m["fetched_at"][:10] for m in mentions)
    distinct_days = len(set(dates))
    if distinct_days < 2:
        return None, distinct_days  # only one calendar day of data — nothing to compare against
    start = datetime.fromisoformat(dates[0]).date()
    end = datetime.fromisoformat(dates[-1]).date()
    span = max((end - start).days, 1)
    mid = start + timedelta(days=span // 2)
    earlier = sum(1 for d in dates if datetime.fromisoformat(d).date() < mid)
    later = sum(1 for d in dates if datetime.fromisoformat(d).date() >= mid)
    if earlier == 0:
        return None, distinct_days  # no "earlier" period to compare against
    return round(100 * (later - earlier) / earlier, 1), distinct_days


# Minimum distinct days of history before a growth/momentum number is treated as
# a reliable business signal rather than noise from a tiny sample.
GROWTH_CONFIDENCE_MIN_DAYS = 7


def _growth_confidence(distinct_days: int) -> str:
    if distinct_days >= GROWTH_CONFIDENCE_MIN_DAYS:
        return "HIGH"
    if distinct_days >= 4:
        return "MEDIUM"
    return "LOW"


def _growth_display(growth, distinct_days: int) -> str:
    if growth is None:
        return "N/A (insufficient date span)"
    confidence = _growth_confidence(distinct_days)
    if confidence == "LOW":
        return f"{growth:+.1f}% (Low confidence — {distinct_days}-day window)"
    return f"{growth:+.1f}%"


def compute_stats(brand: str, brand_mentions: list[dict], competitor_mentions: dict[str, list[dict]]) -> dict:
    """competitor_mentions: {competitor_name: [mentions...]}
    NOTE: sentiment percentages (positive_pct/negative_pct/neutral_pct) are computed
    on ORGANIC mentions only — promotional/ad content is excluded and reported
    separately (see 'promotional' key) so a discount listing can't count as "positive"
    brand sentiment."""
    organic, promo = split_promotional(brand_mentions)
    total = len(organic)
    sentiment_counts = Counter(m["sentiment_label"] for m in organic)
    source_counts = Counter(m["source"] for m in brand_mentions)

    positive_pct = round(100 * sentiment_counts.get("positive", 0) / total, 1) if total else 0
    negative_pct = round(100 * sentiment_counts.get("negative", 0) / total, 1) if total else 0
    neutral_pct = round(100 * sentiment_counts.get("neutral", 0) / total, 1) if total else 0

    sov = {brand: len(brand_mentions)}
    for comp, mentions in competitor_mentions.items():
        sov[comp] = len(mentions)
    total_sov = sum(sov.values()) or 1
    sov_pct = {k: round(100 * v / total_sov, 1) for k, v in sov.items()}

    # --- Competitor benchmarking across every KPI, not just raw mention count ---
    all_brand_sets = {brand: brand_mentions, **competitor_mentions}
    benchmark = {}
    for name, mentions in all_brand_sets.items():
        org, _ = split_promotional(mentions)
        n = len(org)
        counts = Counter(m["sentiment_label"] for m in org)
        growth, growth_days = _mention_growth_pct(mentions)
        benchmark[name] = {
            "total_mentions": len(mentions),
            "share_of_voice_pct": sov_pct.get(name, 0),
            "positive_pct": round(100 * counts.get("positive", 0) / n, 1) if n else 0,
            "negative_pct": round(100 * counts.get("negative", 0) / n, 1) if n else 0,
            "neutral_pct": round(100 * counts.get("neutral", 0) / n, 1) if n else 0,
            "weighted_sentiment_score": weighted_sentiment_score(org),
            "source_diversity": len(set(m["source"] for m in mentions)),
            "mention_growth_pct": growth,
            "mention_growth_confidence": _growth_confidence(growth_days) if growth is not None else "N/A",
            "mention_growth_display": _growth_display(growth, growth_days),
        }

    growth, growth_days = _mention_growth_pct(brand_mentions)
    distinct_days_total = len(set(m["fetched_at"][:10] for m in brand_mentions)) if brand_mentions else 0
    return {
        "brand": brand,
        "total_mentions": total,
        "total_mentions_incl_promo": len(brand_mentions),
        "promotional_count": len(promo),
        "positive_pct": positive_pct,
        "negative_pct": negative_pct,
        "neutral_pct": neutral_pct,
        "source_counts": dict(source_counts),
        "share_of_voice": sov,
        "share_of_voice_pct": sov_pct,
        "weighted_sentiment_score": weighted_sentiment_score(organic),
        "weighted_sentiment_breakdown": weighted_sentiment_breakdown(organic),
        "mention_growth_pct": growth,
        "mention_growth_confidence": _growth_confidence(growth_days) if growth is not None else "N/A",
        "mention_growth_display": _growth_display(growth, growth_days),
        "distinct_days_of_data": distinct_days_total,
        "data_confidence": _growth_confidence(distinct_days_total),
        "benchmark": benchmark,
        "generated_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
    }


def chart_sentiment_trend(brand_mentions: list[dict], min_days: int = 7) -> bytes:
    if not brand_mentions:
        return _empty_chart("Sentiment Trend")

    daily = defaultdict(lambda: Counter())
    for m in brand_mentions:
        date = m["fetched_at"][:10]
        daily[date][m["sentiment_label"]] += 1

    dates = sorted(daily.keys())
    if len(dates) < min_days:
        return _empty_chart(
            "Sentiment Trend",
            f"Need minimum {min_days} days of data (currently {len(dates)}) — a single-point "
            f"or short trend isn't statistically meaningful. Run the pipeline daily to build history.",
        )

    positives = [daily[d].get("positive", 0) for d in dates]
    negatives = [daily[d].get("negative", 0) for d in dates]
    neutrals = [daily[d].get("neutral", 0) for d in dates]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(dates, positives, marker="o", color="#2ecc71", label="Positive")
    ax.plot(dates, negatives, marker="o", color="#e74c3c", label="Negative")
    ax.plot(dates, neutrals, marker="o", color="#95a5a6", label="Neutral")
    ax.set_title("Sentiment Trend")
    ax.set_ylabel("Mentions")
    ax.legend()
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return _fig_to_bytes(fig)


def chart_share_of_voice(sov: dict) -> bytes:
    labels = list(sov.keys())
    values = list(sov.values())

    if not values or sum(values) == 0:
        return _empty_chart("Share of Voice", "No mentions collected for any tracked brand yet")

    colors = plt.cm.Set2.colors
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(values, labels=labels, autopct="%1.1f%%", colors=colors, startangle=90)
    ax.set_title("Share of Voice")
    fig.tight_layout()
    return _fig_to_bytes(fig)


def chart_source_breakdown(source_counts: dict) -> bytes:
    if not source_counts:
        return _empty_chart("Mentions by Source")

    sources = list(source_counts.keys())
    counts = list(source_counts.values())

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(sources, counts, color="#3498db")
    ax.set_title("Mentions by Source")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return _fig_to_bytes(fig)


def chart_benchmark(benchmark: dict, metric: str = "weighted_sentiment_score", title: str = None) -> bytes:
    """Bar chart comparing brand vs competitors on any single benchmark KPI
    (e.g. 'weighted_sentiment_score', 'share_of_voice_pct', 'mention_growth_pct')."""
    if not benchmark:
        return _empty_chart(title or "Competitor Benchmark")

    names = list(benchmark.keys())
    values = [benchmark[n].get(metric, 0) for n in names]
    colors = ["#3498db" if v >= 0 else "#e74c3c" for v in values]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(names, values, color=colors)
    ax.axhline(0, color="#ccc", linewidth=0.8)
    ax.set_title(title or metric.replace("_", " ").title())
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return _fig_to_bytes(fig)


def chart_sentiment_breakdown(sentiment_counts: dict) -> bytes:
    if not sentiment_counts or sum(sentiment_counts.values()) == 0:
        return _empty_chart("Sentiment Breakdown")

    labels = ["positive", "negative", "neutral"]
    values = [sentiment_counts.get(l, 0) for l in labels]
    colors = ["#2ecc71", "#e74c3c", "#95a5a6"]

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(labels, values, color=colors)
    ax.set_title("Sentiment Breakdown")
    ax.set_ylabel("Count")
    fig.tight_layout()
    return _fig_to_bytes(fig)


def to_data_uri(png_bytes: bytes) -> str:
    """Base64-encodes a chart PNG as a data: URI so it can be embedded directly in
    <img src="..."> — used for the local HTML file and for the PDF renderer, both of
    which handle data: URIs natively. For EMAIL specifically, alerts.py automatically
    converts these into reliable cid: inline attachments before sending, since Gmail/
    Outlook commonly strip data: URIs from HTML email bodies."""
    import base64
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def build_full_report_html(brand: str, stats: dict, charts: dict, spike_info: dict = None, health: dict = None) -> str:
    """Builds the same HTML used for the emailed 'full report' — exposed here (not
    just inline inside alerts.py) so run_pipeline.py can also convert it to a PDF
    and save a local copy, exactly like the case-study report already does."""
    status_html = ""
    if spike_info:
        if spike_info.get("is_spike"):
            status_html = (
                f'<p style="background:#fdecea;color:#c0392b;padding:10px;border-radius:6px;">'
                f'<b>CRISIS SPIKE DETECTED</b> ({spike_info.get("method", "combined")}) — '
                f'{spike_info["today_count"]} negative mentions today '
                f'(baseline mean: {spike_info["baseline_mean"]}, z-score: {spike_info.get("z_score")})</p>'
            )
        else:
            status_html = (
                f'<p style="background:#eafaf1;color:#1e8449;padding:10px;border-radius:6px;">'
                f'No spike detected — sentiment is within normal 30-day baseline range.</p>'
            )

    health_html = ""
    if health:
        health_html = (
            f'<h3>Brand Health Score</h3>'
            f'<p style="font-size:24px;font-weight:bold;">{health["overall"]} / 100 — {health["band"]}</p>'
            f'<table cellpadding="6" style="border-collapse: collapse;" border="1">'
            f'<tr><th>Sentiment</th><th>Share of Voice</th><th>Momentum</th><th>Crisis Risk</th></tr>'
            f'<tr><td>{health["components"]["sentiment"]}</td><td>{health["components"]["share_of_voice"]}</td>'
            f'<td>{health["components"]["momentum"]}</td><td>{health["components"]["crisis_risk"]}</td></tr>'
            f'</table>'
        )

    sov_rows = "".join(
        f"<tr><td>{k}</td><td>{v}</td><td>{stats['share_of_voice_pct'].get(k, 0)}%</td></tr>"
        for k, v in stats["share_of_voice"].items()
    )
    source_rows = "".join(
        f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in stats["source_counts"].items()
    )

    def img_tag(key, max_width=500):
        if key not in charts:
            return ""
        return f'<img src="{to_data_uri(charts[key])}" style="max-width:{max_width}px;"><br>'

    html = f"""
    <html>
    <body style="font-family: Arial, sans-serif; color: #222;">
        <h2>Brand Intelligence Report — {brand}</h2>
        <p style="color:#666;">Generated: {stats['generated_at']}</p>
        {status_html}
        {health_html}

        <h3>Summary</h3>
        <table cellpadding="6" style="border-collapse: collapse;" border="1">
            <tr><td><b>Total mentions</b></td><td>{stats['total_mentions']}</td></tr>
            <tr><td><b>Positive</b></td><td>{stats['positive_pct']}%</td></tr>
            <tr><td><b>Negative</b></td><td>{stats['negative_pct']}%</td></tr>
            <tr><td><b>Neutral</b></td><td>{stats['neutral_pct']}%</td></tr>
        </table>

        <h3>Share of Voice</h3>
        <table cellpadding="6" style="border-collapse: collapse;" border="1">
            <tr><th>Brand</th><th>Mentions</th><th>Share</th></tr>
            {sov_rows}
        </table>
        {img_tag('sov', 400)}

        <h3>Sentiment Trend</h3>
        {img_tag('trend', 600)}

        <h3>Sentiment Breakdown</h3>
        {img_tag('sentiment', 500)}

        <h3>Mentions by Source</h3>
        <table cellpadding="6" style="border-collapse: collapse;" border="1">
            <tr><th>Source</th><th>Count</th></tr>
            {source_rows}
        </table>
        {img_tag('source', 500)}

        <h3>Competitor Benchmark (weighted sentiment)</h3>
        {img_tag('benchmark', 500)}

        <h3>Competitor Radar (all KPIs, normalized)</h3>
        {img_tag('radar', 450)}
        <p style="font-size:12px;color:#888;">Each metric independently min-max scaled to 0-100 across the
        tracked brands (lowest raw value = 0, highest = 100) — see the tables above for raw numbers.</p>

        <h3>Sentiment by Source</h3>
        {img_tag('sentiment_by_source', 550)}

        <h3>Source Reliability Weighting</h3>
        {source_reliability_table_html()}

        <h3>Pipeline Architecture</h3>
        {img_tag('pipeline', 700)}

        <p style="color:#999; font-size:12px; margin-top:20px;">
            Automated report from your Brand Intelligence Pipeline.
        </p>
    </body>
    </html>
    """
    return html


def chart_sentiment_by_source(mentions: list[dict]) -> bytes:
    """Stacked bar: for each source, how many positive/negative/neutral mentions —
    answers 'which platform is actually driving the negative sentiment', not just
    which platform has the most volume."""
    if not mentions:
        return _empty_chart("Sentiment by Source")

    by_source = defaultdict(lambda: Counter())
    for m in mentions:
        by_source[m["source"]][m.get("sentiment_label", "neutral")] += 1

    sources = sorted(by_source.keys())
    positives = [by_source[s].get("positive", 0) for s in sources]
    negatives = [by_source[s].get("negative", 0) for s in sources]
    neutrals = [by_source[s].get("neutral", 0) for s in sources]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(sources, positives, color="#2ecc71", label="Positive")
    ax.bar(sources, negatives, bottom=positives, color="#e74c3c", label="Negative")
    bottoms = [p + n for p, n in zip(positives, negatives)]
    ax.bar(sources, neutrals, bottom=bottoms, color="#95a5a6", label="Neutral")
    ax.set_title("Sentiment by Source")
    ax.set_ylabel("Mentions")
    ax.legend()
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return _fig_to_bytes(fig)


def chart_competitor_radar(benchmark: dict) -> bytes:
    """Radar/spider chart comparing every tracked brand across several KPIs at once
    (sentiment, share of voice, growth, source diversity, weighted sentiment) —
    a single glance answers 'who's winning overall', not just on one metric."""
    import numpy as np

    if not benchmark or len(benchmark) < 2:
        return _empty_chart("Competitor Radar", "Need at least 2 tracked brands (primary + 1 competitor) to compare")

    metrics = ["positive_pct", "share_of_voice_pct", "weighted_sentiment_score", "source_diversity", "mention_growth_pct"]
    metric_labels = ["Positive %", "Share of Voice", "Weighted Sentiment", "Source Diversity", "Mention Growth"]

    # Normalize each metric to 0-100 across the tracked brands so very different
    # scales (e.g. weighted_sentiment_score is -1..1, source_diversity is a raw count)
    # can share one radar axis.
    raw = {m: [benchmark[b].get(m) or 0 for b in benchmark] for m in metrics}
    norm_ranges = {}
    for m in metrics:
        vals = raw[m]
        lo, hi = min(vals), max(vals)
        norm_ranges[m] = (lo, hi if hi > lo else lo + 1)

    angles = list(np.linspace(0, 2 * 3.14159265, len(metrics), endpoint=False))
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.5, 5.5), subplot_kw={"projection": "polar"})
    colors = plt.cm.Set2.colors
    for i, (b, vals) in enumerate(benchmark.items()):
        scores = []
        for m in metrics:
            lo, hi = norm_ranges[m]
            v = vals.get(m) or 0
            scores.append(100 * (v - lo) / (hi - lo))
        scores += scores[:1]
        ax.plot(angles, scores, label=b, color=colors[i % len(colors)], linewidth=2)
        ax.fill(angles, scores, color=colors[i % len(colors)], alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=8)
    ax.set_yticklabels([])
    ax.set_title("Competitor Radar (normalized)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)
    fig.tight_layout()
    return _fig_to_bytes(fig)


def source_reliability_table_html() -> str:
    """Renders config.SOURCE_TRUST_WEIGHTS as an HTML table — the weights already
    drive weighted_sentiment_score elsewhere; this just makes them visible/auditable."""
    rows = "".join(
        f"<tr><td>{src}</td><td>{weight}</td></tr>"
        for src, weight in sorted(config.SOURCE_TRUST_WEIGHTS.items(), key=lambda kv: -kv[1])
    )
    return (
        f'<table cellpadding="6" style="border-collapse: collapse;" border="1">'
        f'<tr><th>Source</th><th>Trust Weight</th></tr>{rows}</table>'
        f'<p style="font-size:12px;color:#888;">Higher weight = counts for more in the weighted '
        f'sentiment score (e.g. a wire-service news mention outweighs a low-signal forum hit).</p>'
    )


def chart_pipeline_architecture() -> bytes:
    """Draws the actual ETL pipeline as boxes + arrows — Extract (scrapers) -> Transform
    (dedup, promo-tagging, sentiment scoring, topic/entity modeling) -> Load (MongoDB) ->
    Analyze (anomaly detection, health score) -> Output (dashboard, email, PDF). This is
    the real pipeline this project runs — there's no Kafka/Airflow orchestrator in this
    codebase (it's a single Python script run on a schedule via cron), so the diagram
    reflects the actual architecture rather than implying infrastructure that isn't there."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    stages = [
        ("EXTRACT", "7 free-tier\nscrapers", "#3498db"),
        ("TRANSFORM", "Dedup, promo-tag,\nsentiment, topics, NER", "#9b59b6"),
        ("LOAD", "MongoDB\n(mentions collection)", "#2ecc71"),
        ("ANALYZE", "Anomaly detection,\nHealth Score", "#e67e22"),
        ("OUTPUT", "Dashboard,\nEmail, PDF", "#e74c3c"),
    ]
    box_w, box_h, gap = 1.7, 1.4, 0.35
    x = 0.15
    for title, subtitle, color in stages:
        rect = plt.Rectangle((x, 0.8), box_w, box_h, facecolor=color, alpha=0.85, edgecolor="black", linewidth=1)
        ax.add_patch(rect)
        ax.text(x + box_w / 2, 0.8 + box_h * 0.68, title, ha="center", va="center",
                fontsize=10, fontweight="bold", color="white")
        ax.text(x + box_w / 2, 0.8 + box_h * 0.32, subtitle, ha="center", va="center",
                fontsize=7, color="white")
        next_x = x + box_w + gap
        if next_x < 10:
            ax.annotate("", xy=(next_x - 0.05, 1.5), xytext=(x + box_w + 0.05, 1.5),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="#333"))
        x = next_x

    ax.set_title("Pipeline Architecture (Extract -> Transform -> Load -> Analyze -> Output)", fontsize=10)
    fig.tight_layout()
    return _fig_to_bytes(fig)
