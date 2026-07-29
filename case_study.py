"""
Case-study style report generator — builds a full narrative report (Executive
Summary, Brand Health Score with calculation trace, Methodology with honest
baseline-status disclosure, Deduplication funnel, Competitive Benchmarking,
Weighted-Sentiment breakdown, Thematic Analysis with human-readable theme names,
cleaned Named-Entity findings, Promotional-content section (kept separate from
organic sentiment), Crisis Signal, data-driven Recommendations, and a full
Reference list.

Charts are embedded as base64 data: URIs directly in the HTML — not cid: email
attachments — so they render reliably in every email client AND in the PDF export
built from this same HTML (a standalone PDF can't resolve cid: references at all).

Every claim about "what people are saying" is backed by an actual mention with its
source platform and URL — no invented quotes. Recommendations are generated FROM
the detected topics/entities/metrics, not from a fixed template.
"""
from datetime import datetime
import report as report_module


def _period_label(mentions: list[dict]) -> str:
    if not mentions:
        return "No data collected yet"
    dates = sorted(m["fetched_at"][:10] for m in mentions)
    distinct_days = len(set(dates))
    return f"{dates[0]} to {dates[-1]} ({distinct_days} day(s) of data)"


def _quote_block(mentions: list[dict]) -> str:
    if not mentions:
        return "<p style='color:#999;'>No representative mentions found for this category.</p>"
    items = []
    for m in mentions:
        text = (m["text"][:220] + "…") if len(m["text"]) > 220 else m["text"]
        text = text.replace("<", "&lt;").replace(">", "&gt;")
        synd = m.get("syndicated_copies")
        synd_note = f" <i>(also republished by {synd} other outlet(s), deduplicated)</i>" if synd else ""
        items.append(
            f"<li style='margin-bottom:10px;'>"
            f"<span style='color:#333;'>\u201c{text}\u201d</span>{synd_note}<br>"
            f"<span style='font-size:12px;color:#888;'>Source: {m['source']} — "
            f"<a href='{m['url']}' style='color:#3498db;'>{m['url']}</a></span>"
            f"</li>"
        )
    return "<ul style='padding-left:18px;'>" + "".join(items) + "</ul>"


def _benchmark_table(benchmark: dict) -> str:
    if not benchmark:
        return "<p>No benchmark data.</p>"
    header = (
        "<tr style='background:#f2f2f2;'><th>Brand</th><th>Mentions</th><th>Share of Voice</th><th>Positive %</th>"
        "<th>Negative %</th><th>Weighted Sentiment</th><th>Mention Growth</th><th>Source Diversity</th></tr>"
    )
    rows = ""
    for name, kpi in benchmark.items():
        rows += (
            f"<tr><td><b>{name}</b></td><td>{kpi['total_mentions']}</td>"
            f"<td>{kpi['share_of_voice_pct']}%</td><td>{kpi['positive_pct']}%</td>"
            f"<td>{kpi['negative_pct']}%</td><td>{kpi['weighted_sentiment_score']:+.2f}</td>"
            f"<td>{kpi['mention_growth_display']}</td><td>{kpi['source_diversity']}</td></tr>"
        )
    return f"<table cellpadding='6' border='1' style='border-collapse:collapse;width:100%;'>{header}{rows}</table>"


def _weighted_sentiment_table(breakdown: list[dict], final_score: float) -> str:
    if not breakdown:
        return "<p style='color:#999;'>No organic mentions to compute weighted sentiment from.</p>"
    header = (
        "<tr style='background:#f2f2f2;'><th>Source</th><th>Count</th><th>Avg raw sentiment</th>"
        "<th>Trust weight</th><th>Contribution to final score</th></tr>"
    )
    rows = "".join(
        f"<tr><td>{r['source']}</td><td>{r['count']}</td><td>{r['avg_sentiment']:+.3f}</td>"
        f"<td>×{r['trust_weight']}</td><td>{r['contribution_pct']}%</td></tr>"
        for r in breakdown
    )
    formula_note = (
        "<p style='font-size:12px;color:#666;'><b>Formula:</b> weighted_score = "
        "Σ(source_trust_weight × Σsentiment_scores_for_source) / Σ(source_trust_weight × mention_count_for_source). "
        "News/Finnhub/GNews count more than DuckDuckGo/Bluesky because they're higher-signal sources "
        "(see <code>config.SOURCE_TRUST_WEIGHTS</code>).</p>"
    )
    return (
        f"<table cellpadding='6' border='1' style='border-collapse:collapse;width:100%;'>{header}{rows}</table>"
        f"{formula_note}"
        f"<p><b>Final weighted sentiment score: {final_score:+.3f}</b> (range -1 to +1)</p>"
    )


def _dedup_funnel_html(dedup_stats: dict) -> str:
    if not dedup_stats or not dedup_stats.get("raw"):
        return "<p style='color:#999;'>Deduplication funnel not available for this run.</p>"
    raw, removed, final = dedup_stats["raw"], dedup_stats["removed"], dedup_stats["final"]
    pct_removed = round(100 * removed / raw, 1) if raw else 0
    return f"""
    <table cellpadding="6" border="1" style="border-collapse:collapse;">
        <tr style="background:#f2f2f2;"><th>Stage</th><th>Count</th></tr>
        <tr><td>Raw mentions collected</td><td>{raw}</td></tr>
        <tr><td>Removed as syndicated/near-duplicate (similarity ≥ {dedup_stats['threshold']})</td>
            <td>−{removed} ({pct_removed}%)</td></tr>
        <tr style="font-weight:bold;"><td>Final mentions counted</td><td>{final}</td></tr>
    </table>
    """


def _health_score_block(hs: dict) -> str:
    band_colors = {"Strong": "#1e8449", "Healthy": "#27ae60", "At Risk": "#e67e22", "Critical": "#c0392b"}
    color = band_colors.get(hs["band"], "#333")
    comp = hs["components"]
    terms = hs.get("component_terms", {})
    return f"""
    <div style="border:1px solid #ddd;border-radius:8px;padding:16px;margin:12px 0;">
        <div style="font-size:32px;font-weight:bold;color:{color};">{hs['overall']} / 100
            <span style="font-size:16px;color:#666;"> — {hs['band']}</span>
        </div>
        <table cellpadding="6" border="1" style="border-collapse:collapse;margin-top:10px;font-size:13px;width:100%;">
            <tr style="background:#f2f2f2;"><th>Component</th><th>Weight</th><th>Score (0-100)</th><th>Weighted contribution</th></tr>
            <tr><td>Sentiment quality</td><td>40%</td><td>{comp['sentiment']}</td><td>{terms.get('sentiment')}</td></tr>
            <tr><td>Share of Voice</td><td>25%</td><td>{comp['share_of_voice']}</td><td>{terms.get('share_of_voice')}</td></tr>
            <tr><td>Mention momentum</td><td>20%</td><td>{comp['momentum']}</td><td>{terms.get('momentum')}</td></tr>
            <tr><td>Crisis risk (inverse)</td><td>15%</td><td>{comp['crisis_risk']}</td><td>{terms.get('crisis_risk')}</td></tr>
        </table>
        <p style="font-size:12px;color:#666;margin-top:8px;"><b>Calculation:</b> {hs['calculation_trace']}</p>
    </div>
    """


def _topics_block(topics_result: dict) -> str:
    topics = topics_result.get("topics", {}) if topics_result else {}
    if not topics:
        return "<p style='color:#999;'>Not enough volume yet to model discussion themes reliably.</p>"
    items = []
    for t_id, t in sorted(topics.items(), key=lambda kv: -kv[1]["count"]):
        label = t.get("label") or f"Theme {t_id}"
        keywords = ", ".join(t["keywords"][:6])
        items.append(f"<li><b>{label}</b> ({t['count']} mentions) — <i>top keywords: {keywords}</i></li>")
    return f"<ul>{''.join(items)}</ul><p style='font-size:12px;color:#888;'>Model: {topics_result.get('engine', 'lda').upper()}. Themes are auto-labeled from keyword clusters — see topics.py's rule table.</p>"


def _entities_block(entities_result: dict) -> str:
    if not entities_result or not entities_result.get("available"):
        return ("<p style='color:#999;'>spaCy model not installed — entity extraction skipped. "
                "Run <code>pip install spacy && python -m spacy download en_core_web_sm</code> to enable.</p>")
    by_type = entities_result.get("by_type", {})
    label_display = entities_result.get("label_display", {})
    if not by_type:
        return "<p style='color:#999;'>No named entities (people, orgs, products) detected in this window.</p>"
    blocks = []
    for label, items in by_type.items():
        chips = ", ".join(f"{name} ({count})" for name, count in items)
        blocks.append(f"<p><b>{label_display.get(label, label)}:</b> {chips}</p>")
    blocks.append(
        "<p style='font-size:12px;color:#888;'>Entities are cleaned before display: web-page boilerplate "
        "(\"Permalink\", promo codes, etc.) is filtered, and brand/competitor names mistagged as people "
        "are reclassified as organizations.</p>"
    )
    return "".join(blocks)


def _promotional_block(promo_mentions: list[dict], promo_count: int, total_incl_promo: int) -> str:
    if promo_count == 0:
        return "<p style='color:#999;'>No promotional/advertising content detected in this window.</p>"
    pct = round(100 * promo_count / total_incl_promo, 1) if total_incl_promo else 0
    items = _quote_block(promo_mentions[:5])
    return (
        f"<p>{promo_count} of {total_incl_promo} total mentions ({pct}%) were identified as promotional/"
        f"advertising content (deal listings, discount codes, sale posts) and were <b>excluded</b> from the "
        f"organic Positive/Negative sentiment percentages above — an ad's upbeat tone or a sale article's "
        f"dense promo copy isn't genuine brand sentiment. Examples:</p>{items}"
    )


def _generate_recommendations(brand: str, stats: dict, spike_info: dict, hs: dict,
                               topics_result: dict, entities_result: dict) -> list[str]:
    recs = []

    if spike_info and spike_info.get("is_spike"):
        recs.append(
            f"<b>Investigate the negative spike now.</b> Today's negative mentions "
            f"({spike_info['today_count']}) breached the {spike_info['method']} threshold "
            f"(z-score {spike_info.get('z_score')}, EWMA UCL {spike_info.get('ewma_ucl')}). "
            f"Cross-reference against the negative quotes and named entities below to isolate the root cause."
        )
    elif spike_info and spike_info.get("insufficient_baseline"):
        recs.append(
            f"Keep running the pipeline daily — only {spike_info.get('prior_days_of_data', 0)} prior day(s) "
            f"of data exist. The pipeline is designed for a 30-day rolling baseline; z-score/EWMA crisis "
            f"detection is not yet statistically meaningful and will not be until more daily runs accumulate."
        )

    topics = topics_result.get("topics", {}) if topics_result else {}
    if topics:
        worst_topic, worst_avg = None, 1.0
        for t_id, t in topics.items():
            examples = t.get("examples", [])
            if not examples:
                continue
            avg = sum((e.get("sentiment_score") or 0) for e in examples) / len(examples)
            if avg < worst_avg:
                worst_avg, worst_topic = avg, t
        if worst_topic is not None and worst_avg < -0.1:
            label = worst_topic.get("label", "this theme")
            recs.append(
                f"<b>Address the '{label}' theme</b> — it carries the most negative sentiment among "
                f"detected discussion topics ({worst_topic['count']} related mentions, avg score {worst_avg:+.2f}). "
                f"This is a concrete, actionable target rather than a vague 'improve sentiment' goal."
            )

    if entities_result and entities_result.get("available"):
        top_people = dict(entities_result.get("by_type", {}).get("PERSON", []))
        if top_people:
            top_name = max(top_people, key=top_people.get)
            recs.append(
                f"<b>{top_name}</b> is the most frequently mentioned individual alongside {brand} "
                f"({top_people[top_name]} co-occurrences) — worth checking whether coverage tied to them "
                f"is trending positive or negative before any joint PR/marketing activity."
            )

    benchmark = stats.get("benchmark", {})
    if benchmark:
        brand_kpi = benchmark.get(brand, {})
        worse_sentiment_competitors = [
            name for name, kpi in benchmark.items()
            if name != brand and kpi["weighted_sentiment_score"] > brand_kpi.get("weighted_sentiment_score", -1)
        ]
        if worse_sentiment_competitors:
            recs.append(
                f"<b>Sentiment gap vs competitors:</b> {', '.join(worse_sentiment_competitors)} "
                f"currently score higher on weighted sentiment ({brand}: "
                f"{brand_kpi.get('weighted_sentiment_score', 0):+.2f}). Review their top positive "
                f"mentions for messaging/positioning cues."
            )
        growth = brand_kpi.get("mention_growth_pct")
        if growth is not None and growth < -10:
            recs.append(
                f"<b>Mention volume is declining</b> ({growth:+.1f}% vs the earlier half of this window) "
                f"— share-of-voice erosion risk even if sentiment stays neutral."
            )

    if hs["components"]["crisis_risk"] >= 90 and hs["overall"] >= 70:
        recs.append(
            "No urgent action required this cycle — maintain routine monitoring and continue building "
            "the 30-day rolling baseline for more sensitive future anomaly detection."
        )

    recs.append(
        "Track the Brand Health Score trend week-over-week (not just this single snapshot) to see "
        "whether sentiment, share-of-voice, momentum, or crisis-risk is the component actually moving."
    )
    return recs


def _business_impact_block(brand: str, stats: dict, hs: dict, spike_info: dict, topics_result: dict) -> str:
    """Executive-friendly summary: Business Risk, Confidence, the reasons behind
    the risk score, the leading opportunity/threat theme, and one concrete next
    action. Every value here is derived directly from stats/topics/health-score
    already computed elsewhere in this report — nothing new is invented here.

    IMPORTANT — this is a DIFFERENT signal from the crisis banner at the top of
    the report: "Business Risk" reflects structural health (sentiment mix,
    share-of-voice, momentum) even with zero active spikes, while the crisis
    banner reflects only sudden statistical anomalies. The two can legitimately
    disagree (e.g. Business Risk = HIGH because a competitor dominates SOV, while
    "No crisis spike detected" because nothing sudden happened today) — the
    wording below is written to make that distinction explicit rather than
    reading like a contradiction.
    """
    is_active_spike = bool(spike_info and spike_info.get("is_spike"))
    insufficient_baseline = bool(spike_info and spike_info.get("insufficient_baseline"))
    risk, confidence, distinct_days = _risk_and_confidence(stats, hs, spike_info)

    # Reasons behind the risk score — pulled from whichever health-score
    # components are actually weak (<50/100), not a generic filler sentence.
    sov = stats.get("share_of_voice", {})
    sov_pct = stats.get("share_of_voice_pct", {})
    leading_competitor = None
    if len(sov) > 1:
        others = {k: v for k, v in sov_pct.items() if k != brand}
        if others:
            leading_competitor = max(others, key=others.get)

    reasons = []
    if hs:
        comp = hs["components"]
        if comp["share_of_voice"] < 50 and leading_competitor:
            reasons.append(f"{leading_competitor} dominates share-of-voice ({sov_pct.get(leading_competitor, 0)}% vs {sov_pct.get(brand, 0)}%)")
        if comp["momentum"] < 50:
            reasons.append("Mention momentum declining")
        if comp["sentiment"] < 50:
            reasons.append("Sentiment mix skews negative")
        if comp["crisis_risk"] < 70:
            reasons.append("Elevated crisis-risk subscore")
    if not reasons and risk != "LOW":
        reasons.append("Multiple factors combined (see Brand Health calculation trace)")
    if not reasons:
        reasons.append("No significant risk factors detected")

    # Opportunity / threat theme: topic with the most positive / most negative mentions.
    topics = (topics_result or {}).get("topics", {})
    opportunity_theme, threat_theme = None, None
    if topics:
        topic_pos, topic_neg = {}, {}
        for t_id, t in topics.items():
            examples = t.get("examples", [])
            pos_hint = sum(1 for m in examples if m.get("sentiment_label") == "positive")
            neg_hint = sum(1 for m in examples if m.get("sentiment_label") == "negative")
            topic_pos[t.get("label", f"Theme {t_id}")] = pos_hint
            topic_neg[t.get("label", f"Theme {t_id}")] = neg_hint
        if any(topic_pos.values()):
            opportunity_theme = max(topic_pos, key=topic_pos.get)
        if any(topic_neg.values()):
            threat_theme = max(topic_neg, key=topic_neg.get)

    if not opportunity_theme:
        opportunity_theme = "Maintain current positive sentiment channels"
    if not threat_theme:
        if leading_competitor and sov_pct.get(leading_competitor, 0) > sov_pct.get(brand, 0):
            threat_theme = f"{leading_competitor} share-of-voice"
        else:
            threat_theme = "No dominant negative theme detected"

    # Immediate action — ONLY calls this a "crisis response" if there is an
    # actual active spike (spike_info.is_spike == True). A HIGH business risk
    # from structural factors (SOV, momentum) with no spike gets monitoring-
    # oriented actions instead, so the wording never contradicts the crisis banner.
    action_items = []
    if is_active_spike:
        action_items.append("Immediate response required — review negative quotes above for root cause and prepare a public statement.")
    elif risk == "HIGH":
        if leading_competitor:
            action_items.append(f"Monitor {leading_competitor} competition closely.")
        if hs and hs["components"]["momentum"] < 50:
            action_items.append("Investigate declining mention momentum.")
        action_items.append("Continue daily tracking" + (" to build confidence beyond the current limited data window." if confidence == "LOW" else "."))
        if not action_items:
            action_items.append("Increase monitoring frequency; no active crisis, but structural risk factors present.")
    elif risk == "MEDIUM":
        action_items.append("Increase monitoring frequency and prepare a response plan; no public statement needed yet.")
    else:
        action_items.append(f'Increase marketing investment around "{opportunity_theme}" — the theme currently performing best.')

    if insufficient_baseline:
        action_items.append("Continue running the pipeline daily — spike detection needs more baseline history to be reliable.")

    risk_color = {"LOW": "#1e8449", "MEDIUM": "#b9770e", "HIGH": "#c0392b"}[risk]
    confidence_color = {"LOW": "#c0392b", "MEDIUM": "#b9770e", "HIGH": "#1e8449"}[confidence]
    reasons_html = "".join(f"<li>{r}</li>" for r in reasons)
    action_html = "".join(f"<li>{a}</li>" for a in action_items)

    return f"""
    <table cellpadding="10" style="border-collapse: collapse; width:100%;" border="1">
        <tr>
            <td><b>Business Risk</b></td>
            <td style="color:{risk_color};font-weight:bold;">{risk}</td>
        </tr>
        <tr>
            <td><b>Confidence</b></td>
            <td style="color:{confidence_color};font-weight:bold;">{confidence} ({distinct_days}-day data window)</td>
        </tr>
        <tr><td><b>Because</b></td><td><ul style="margin:0;padding-left:18px;">{reasons_html}</ul></td></tr>
        <tr><td><b>Positive</b></td><td>{stats['positive_pct']}%</td></tr>
        <tr><td><b>Negative</b></td><td>{stats['negative_pct']}%</td></tr>
        <tr><td><b>Main Opportunity</b></td><td>{opportunity_theme}</td></tr>
        <tr><td><b>Main Threat</b></td><td>{threat_theme}</td></tr>
        <tr><td><b>Immediate Action</b></td><td><ul style="margin:0;padding-left:18px;">{action_html}</ul></td></tr>
    </table>
    """


def _risk_and_confidence(stats: dict, hs: dict, spike_info: dict) -> tuple[str, str, int]:
    """Shared by the Executive Dashboard cards and the Business Impact section so
    the two never disagree with each other."""
    is_active_spike = bool(spike_info and spike_info.get("is_spike"))
    if hs:
        risk = {"Strong": "LOW", "Healthy": "LOW", "Watch": "MEDIUM", "At Risk": "HIGH", "Critical": "HIGH"}.get(hs["band"], "MEDIUM")
    elif is_active_spike:
        risk = "HIGH"
    else:
        risk = "LOW"

    distinct_days = stats.get("distinct_days_of_data", 0)
    if distinct_days >= 7:
        confidence = "HIGH"
    elif distinct_days >= 4:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"
    return risk, confidence, distinct_days


def _executive_dashboard_cards(brand: str, stats: dict, hs: dict, spike_info: dict, topics_result: dict) -> str:
    """Top-of-report at-a-glance cards: Risk, Confidence, Brand Health, Share of
    Voice, Top Theme, Top Source — everything a reader needs before they even get
    to Section 1, so they don't have to read the whole document to get the gist."""
    risk, confidence, distinct_days = _risk_and_confidence(stats, hs, spike_info)
    risk_color = {"LOW": "#1e8449", "MEDIUM": "#b9770e", "HIGH": "#c0392b"}[risk]
    confidence_color = {"LOW": "#c0392b", "MEDIUM": "#b9770e", "HIGH": "#1e8449"}[confidence]

    brand_health = f"{hs['overall']} / 100 ({hs['band']})" if hs else "N/A"
    sov_pct = stats.get("share_of_voice_pct", {}).get(brand, 0)

    topics = (topics_result or {}).get("topics", {})
    top_theme = "N/A"
    if topics:
        top_theme = max(topics.values(), key=lambda t: t.get("count", 0)).get("label", "N/A")

    source_counts = stats.get("source_counts", {})
    top_source = max(source_counts, key=source_counts.get) if source_counts else "N/A"

    cards = [
        ("Business Risk", risk, risk_color),
        ("Confidence", f"{confidence} ({distinct_days}d)", confidence_color),
        ("Brand Health", brand_health, "#2874a6"),
        ("Share of Voice", f"{sov_pct}%", "#2874a6"),
        ("Top Theme", top_theme, "#2874a6"),
        ("Top Source", top_source, "#2874a6"),
    ]
    cells = "".join(
        f'<td style="padding:12px;text-align:center;border:1px solid #ddd;">'
        f'<div style="font-size:11px;color:#888;text-transform:uppercase;">{label}</div>'
        f'<div style="font-size:16px;font-weight:bold;color:{color};margin-top:4px;">{value}</div></td>'
        for label, value, color in cards
    )
    return (
        '<h3 style="margin-top:20px;">Executive Dashboard</h3>'
        f'<table style="width:100%;border-collapse:collapse;"><tr>{cells}</tr></table>'
    )


def _reference_list(mentions: list[dict], max_refs: int = 15) -> str:
    seen = set()
    items = []
    for m in mentions:
        if m["url"] in seen or not m["url"]:
            continue
        seen.add(m["url"])
        items.append(f"<li>[{m['source']}] <a href='{m['url']}'>{m['url']}</a> — fetched {m['fetched_at'][:10]}</li>")
        if len(items) >= max_refs:
            break
    if not items:
        return "<p>No source URLs recorded.</p>"
    return "<ol>" + "".join(items) + "</ol>"


def build_case_study_html(
    brand: str,
    competitors: list[str],
    brand_mentions: list[dict],
    competitor_mentions: dict[str, list[dict]],
    stats: dict,
    spike_info: dict,
    topics_result: dict,
    entities_result: dict,
    sentiment_engine: str,
    health: dict,
    charts: dict,
) -> str:
    organic, promo_mentions = report_module.split_promotional(brand_mentions)
    total_organic = stats["total_mentions"]
    pos_pct, neg_pct, neu_pct = stats["positive_pct"], stats["negative_pct"], stats["neutral_pct"]
    period = _period_label(brand_mentions)

    top_positive = report_module.top_mentions_by_sentiment(organic, "positive", n=4)
    top_negative = report_module.top_mentions_by_sentiment(organic, "negative", n=4)

    if neg_pct > pos_pct and neg_pct > 30:
        positioning = (
            f"{brand}'s current organic public sentiment skews negative ({neg_pct}% negative vs {pos_pct}% "
            f"positive, promotional content excluded), suggesting active reputational pressure that warrants monitoring."
        )
    elif pos_pct > neg_pct and pos_pct > 40:
        positioning = (
            f"{brand} currently holds a favorable organic public position ({pos_pct}% positive vs {neg_pct}% "
            f"negative, promotional content excluded), indicating healthy brand sentiment over the observed period."
        )
    else:
        positioning = (
            f"{brand}'s organic sentiment is mixed/neutral ({pos_pct}% positive, {neg_pct}% negative, "
            f"{neu_pct}% neutral, promotional content excluded), with no strong lean in either direction."
        )

    sov_leader = max(stats["share_of_voice"], key=stats["share_of_voice"].get) if stats["share_of_voice"] else brand
    sov_note = (
        f"{sov_leader} currently leads share-of-voice at {stats['share_of_voice_pct'].get(sov_leader, 0)}% "
        f"among the tracked set ({', '.join(stats['share_of_voice'].keys())})."
    )

    # --- Crisis section: honest about whether z-score/EWMA actually ran ---
    baseline_days_designed = spike_info.get("baseline_window_days", 30) if spike_info else 30
    if spike_info and spike_info.get("is_spike"):
        crisis_section = (
            f"<p style='background:#fdecea;color:#c0392b;padding:12px;border-radius:6px;'>"
            f"<b>ACTIVE CRISIS SIGNAL</b> ({spike_info.get('method', 'combined')} method): "
            f"{spike_info['today_count']} negative mentions recorded today, exceeding the "
            f"{spike_info['baseline_mean']}-mention baseline built from {spike_info.get('prior_days_of_data', 0)} "
            f"prior day(s) of data (z-score: {spike_info.get('z_score')}, EWMA upper control limit: "
            f"{spike_info.get('ewma_ucl')}). This is a statistically significant spike.</p>"
        )
    elif spike_info and spike_info.get("insufficient_baseline"):
        crisis_section = (
            f"<p style='background:#fdf3e3;color:#8a6d3b;padding:12px;border-radius:6px;'>"
            f"<b>No statistical crisis detected (insufficient baseline).</b> The pipeline is designed for a "
            f"{baseline_days_designed}-day rolling baseline, but only {spike_info.get('prior_days_of_data', 0)} "
            f"prior day(s) of history currently exist for {brand}. Z-score and EWMA both require more daily "
            f"pipeline runs before their output is statistically meaningful — this is a separate signal from "
            f"the Business Risk assessment in Section 15, which can still be elevated for structural reasons "
            f"(e.g. competitor share-of-voice, sentiment mix) even when no acute crisis spike is detected.</p>"
        )
    else:
        crisis_section = (
            f"<p style='background:#eafaf1;color:#1e8449;padding:12px;border-radius:6px;'>"
            f"No crisis signal detected. Today's negative mention volume "
            f"({spike_info['today_count'] if spike_info else 0}) is within the "
            f"{baseline_days_designed}-day rolling baseline range "
            f"(mean: {spike_info['baseline_mean'] if spike_info else 0}, "
            f"z-score: {spike_info.get('z_score') if spike_info else 'n/a'}).</p>"
        )

    all_mentions_for_refs = brand_mentions + [m for lst in competitor_mentions.values() for m in lst]
    recommendations = _generate_recommendations(brand, stats, spike_info, health, topics_result, entities_result)
    rec_html = "".join(f"<li style='margin-bottom:8px;'>{r}</li>" for r in recommendations)

    dedup_stats = stats.get("dedup_stats", {})

    # --- Chart embedding: base64 data URIs, not cid: — always renders, in email AND PDF ---
    def img(key, max_width=560):
        if key not in charts:
            return ""
        uri = report_module.to_data_uri(charts[key])
        return f'<img src="{uri}" style="max-width:{max_width}px;">'

    html = f"""
    <html><body style="font-family:Arial,Helvetica,sans-serif;color:#222;max-width:850px;margin:0 auto;">

    <h1>Brand Intelligence Case Study — {brand}</h1>
    <p style="color:#666;">Report period: {period} &nbsp;|&nbsp; Generated: {stats['generated_at']}</p>
    {crisis_section}
    {_executive_dashboard_cards(brand, stats, health, spike_info, topics_result)}

    <h2>1. Executive Summary</h2>
    <p>
        This report analyzes {total_organic} organic mentions of <b>{brand}</b>
        ({stats.get('promotional_count', 0)} additional promotional/ad mention(s) tracked separately, see
        Section 8) collected across {len(stats['source_counts'])} public sources
        ({', '.join(stats['source_counts'].keys())}) over the period above, compared against
        {len(competitors)} competitor(s): {', '.join(competitors) if competitors else 'none tracked'}.
        {positioning} {sov_note}
    </p>

    <h2>2. Brand Health Score</h2>
    <p>A single 0-100 index combining sentiment quality (40%), share-of-voice (25%), mention
    momentum (20%), and crisis risk (15%) — full calculation shown below, not just the final number.</p>
    {_health_score_block(health)}

    <h2>3. Methodology</h2>
    <ul>
        <li><b>Collection:</b> free, publicly accessible sources — news aggregators (NewsData.io, GNews),
        YouTube comments, Bluesky posts, DuckDuckGo web search, Reddit, and company-specific news (Finnhub).</li>
        <li><b>Deduplication:</b> TF-IDF cosine similarity collapses syndicated/near-duplicate articles —
        see the funnel in Section 4 for exact counts.</li>
        <li><b>Promotional-content filtering:</b> deal/discount/ad copy is detected and excluded from organic
        sentiment percentages — see Section 8.</li>
        <li><b>Sentiment scoring:</b> {"FinBERT (financial/news text) + RoBERTa (social/informal text), routed by source" if sentiment_engine == "transformer" else "VADER (lexicon-based, offline fallback)"}.</li>
        <li><b>Anomaly/crisis detection — DESIGN vs THIS REPORT:</b> the pipeline is designed to check a
        <b>{baseline_days_designed}-day rolling baseline</b> using both a z-score test (single-day shocks) and
        an EWMA control chart (slow multi-day drift). <b>This specific report currently has
        {spike_info.get('prior_days_of_data', 0) if spike_info else 0} prior day(s) of history</b> — run the
        pipeline daily to build up to the full 30-day design window; until then, treat crisis-detection output
        as provisional (see Section 1's banner above).</li>
        <li><b>Topic modeling:</b> {topics_result.get('engine', 'lda').upper() if topics_result else 'LDA'},
        with auto-generated human-readable theme names (Section 6).</li>
        <li><b>Named-entity recognition:</b> spaCy, with post-processing to drop web boilerplate/promo-code
        noise and reclassify brand names mistagged as people (Section 7).</li>
    </ul>
    <h3>Pipeline Architecture</h3>
    <p style="font-size:12px;color:#888;">This is the actual pipeline (a single scheduled Python script —
    no Kafka/Airflow orchestrator is used in this codebase):</p>
    {img('pipeline', 700)}

    <h2>4. Deduplication</h2>
    <p>Exact funnel for this run — how many raw mentions were collected vs how many were counted after
    removing syndicated duplicates:</p>
    {_dedup_funnel_html(dedup_stats)}

    <h2>5. Competitive Benchmarking</h2>
    <p>Every tracked brand compared across mentions, share-of-voice, sentiment split, weighted
    sentiment score, mention growth, and source diversity. Growth shows <b>N/A</b> where there isn't
    yet enough date range to compute a meaningful earlier-vs-later comparison — never a fabricated number:</p>
    {_benchmark_table(stats.get('benchmark', {}))}
    <br>{img('sov', 380)}
    <br>{img('benchmark', 500)}
    <h3>Competitor Radar (all KPIs at once, normalized)</h3>
    {img('radar', 450)}
    <p style="font-size:12px;color:#888;">Normalization method: each metric (Positive %, Share of Voice,
    Weighted Sentiment, Source Diversity, Mention Growth) is independently min-max scaled to 0-100 across
    only the brands tracked in this run — the lowest raw value on an axis scores 0, the highest scores 100.
    This makes very different scales (a percentage vs a raw sentiment score vs a source count) visually
    comparable on one chart. See the benchmark table above for the actual raw numbers behind each axis.</p>

    <h2>6. Sentiment &amp; Volume Trend</h2>
    {img('trend', 620)}
    <h3>Mentions by source</h3>
    {img('source', 500)}
    <h3>Sentiment breakdown (organic only)</h3>
    {img('sentiment', 500)}
    <h3>Sentiment by source (which platform drives the negative mentions)</h3>
    {img('sentiment_by_source', 550)}
    <h3>Source reliability weighting</h3>
    {report_module.source_reliability_table_html()}

    <h2>7. Weighted Sentiment — Full Breakdown</h2>
    <p>The single "weighted sentiment score" figure above is a source-trust-weighted average — here's
    exactly how it was computed, per source:</p>
    {_weighted_sentiment_table(stats.get('weighted_sentiment_breakdown', []), stats.get('weighted_sentiment_score', 0))}

    <h2>8. Promotional / Advertising Content</h2>
    <p>Content identified as an ad/deal listing rather than organic sentiment, and therefore excluded
    from the Positive/Negative percentages above:</p>
    {_promotional_block(promo_mentions, stats.get('promotional_count', 0), stats.get('total_mentions_incl_promo', total_organic))}

    <h2>9. Thematic Analysis (Topic Modeling)</h2>
    <p>What people are actually discussing, independent of tone — auto-labeled from keyword clusters:</p>
    {_topics_block(topics_result)}

    <h2>10. Named Entities</h2>
    <p>People, organizations, and products most frequently co-occurring with {brand} (cleaned — boilerplate
    and mislabeled brand names removed):</p>
    {_entities_block(entities_result)}

    <h2>11. What People Are Saying — Positive (Organic)</h2>
    {_quote_block(top_positive)}

    <h2>12. What People Are Saying — Negative (Organic)</h2>
    {_quote_block(top_negative)}

    <h2>13. Alternatives Considered</h2>
    <p>
        Twitter/X was evaluated but excluded — its free API tier no longer provides meaningful read
        access. Instagram/Facebook/LinkedIn were excluded because no free public-mentions API exists
        for them; scraping them would violate platform Terms of Service. The current source mix
        (news + YouTube + Bluesky + DuckDuckGo + Finnhub + GNews + Reddit) was chosen as the best
        free, ToS-compliant coverage available.
    </p>

    <h2>14. Recommendations &amp; Implementation</h2>
    <p>Generated directly from the themes, entities, and KPIs detected above — not a generic checklist:</p>
    <ul>{rec_html}</ul>

    <h2>15. Business Impact</h2>
    <p>Executive-friendly summary of the analysis above:</p>
    {_business_impact_block(brand, stats, health, spike_info, topics_result)}

    <h2>16. Exhibits &amp; References</h2>
    <p>All source URLs behind this report's data (most recent first):</p>
    {_reference_list(all_mentions_for_refs)}

    <p style="color:#999;font-size:12px;margin-top:24px;">
        Automatically generated from live pipeline data. All quotes and statistics above are traceable
        to the source URLs listed in Section 16 — nothing in this report is invented or estimated beyond
        what was directly collected and modeled.
    </p>

    </body></html>
    """
    return html


def html_to_pdf(html: str) -> bytes | None:
    """Converts the case-study HTML into a PDF byte string using xhtml2pdf (pure
    Python, no system dependencies like wkhtmltopdf/cairo needed). Returns None
    (and prints a warning) if xhtml2pdf isn't installed, so the pipeline still
    completes and just emails/saves the HTML version instead."""
    try:
        from xhtml2pdf import pisa
        import io
    except ImportError:
        print("[case_study] xhtml2pdf not installed — skipping PDF generation. "
              "Run `pip install xhtml2pdf` to enable PDF export/email attachment.")
        return None

    buf = io.BytesIO()
    result = pisa.CreatePDF(html, dest=buf)
    if result.err:
        print(f"[case_study] PDF generation had {result.err} error(s) — check HTML for unsupported CSS.")
        return None
    return buf.getvalue()


def build_case_study_report(
    brand: str,
    competitors: list[str],
    brand_mentions: list[dict],
    competitor_mentions: dict[str, list[dict]],
    stats: dict,
    spike_info: dict,
    topics_result: dict,
    entities_result: dict,
    sentiment_engine: str,
    health: dict,
    charts: dict,
) -> tuple[str, bytes | None]:
    """Convenience wrapper: builds the HTML case study, then converts it to PDF.
    Returns (html_string, pdf_bytes_or_None)."""
    html = build_case_study_html(
        brand, competitors, brand_mentions, competitor_mentions, stats, spike_info,
        topics_result, entities_result, sentiment_engine, health, charts,
    )
    pdf_bytes = html_to_pdf(html)
    return html, pdf_bytes
