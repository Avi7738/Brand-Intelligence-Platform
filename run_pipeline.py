"""
Main pipeline: fetch mentions for a brand + competitors -> dedupe -> tag promotional
content -> score sentiment -> store in MongoDB -> check for anomaly (30-day z-score +
EWMA) -> topic-model -> extract entities -> compute Brand Health Score -> send
alert/report/PDF if needed.

Usage:
    python run_pipeline.py --brand "Nike" --competitors "Adidas,Puma"
    python run_pipeline.py --brand "Nike" --competitors "Adidas,Puma" --send-report
    python run_pipeline.py --brand "Nike" --competitors "Adidas,Puma" --case-study
    python run_pipeline.py --brand "Nike" --competitors "Adidas,Puma" --case-study --days 30

Design note on robustness: every optional/advanced step (dedup, promo-tagging, topics,
NER, health score, chart building, PDF conversion) is wrapped so a failure in ONE step
for ONE brand never kills the whole run — it's logged and the pipeline degrades
gracefully (e.g. skips that enrichment, keeps raw mentions) instead of crashing,
regardless of which brand/competitor names you throw at it.
"""
import argparse
import traceback
from storage import init_db, insert_mentions, fetch_mentions, log_alert
from sentiment import score_mentions, _resolve_engine
from anomaly import detect_spike
from alerts import send_crisis_alert, send_full_report, send_case_study_report
import report as report_module
import case_study
from scrapers import (
    news_scraper, youtube_scraper, ddg_scraper, bluesky_scraper,
    finnhub_scraper, gnews_scraper, reddit_scraper,
)
import config

# --- Optional enrichment modules: import defensively so a missing dependency
# (e.g. torch/spacy not installed, spacy model not downloaded) degrades the
# pipeline instead of crashing it outright for every brand. ---
try:
    from dedup import deduplicate_with_stats
except Exception as e:
    print(f"[startup] dedup module unavailable ({e}) — deduplication will be skipped.")
    deduplicate_with_stats = None

try:
    from promo import tag_promotional
except Exception as e:
    print(f"[startup] promo module unavailable ({e}) — promotional tagging will be skipped.")
    tag_promotional = None

try:
    from topics import extract_topics
except Exception as e:
    print(f"[startup] topics module unavailable ({e}) — topic modeling will be skipped in case studies.")
    extract_topics = None

try:
    from ner import extract_entities
except Exception as e:
    print(f"[startup] ner module unavailable ({e}) — named-entity extraction will be skipped in case studies.")
    extract_entities = None

try:
    from health_score import compute_health_score
except Exception as e:
    print(f"[startup] health_score module unavailable ({e}) — health score will be skipped.")
    compute_health_score = None


def collect_for_brand(brand: str) -> list[dict]:
    """Each source is already individually try/except-guarded inside its own scraper
    module (missing keys, network errors, rate limits all just skip that one source),
    so a bad brand name or a down API never stops the others from contributing data."""
    all_mentions = []
    for name, fn in [
        ("news", news_scraper.fetch), ("youtube", youtube_scraper.fetch),
        ("duckduckgo", ddg_scraper.fetch), ("bluesky", bluesky_scraper.fetch),
        ("finnhub", finnhub_scraper.fetch), ("gnews", gnews_scraper.fetch),
        ("reddit", reddit_scraper.fetch),
    ]:
        try:
            all_mentions += fn(brand)
        except Exception as e:
            print(f"[{name}] unexpected error for '{brand}' (skipping this source): {e}")
    return all_mentions


def process_brand_mentions(brand: str, mentions: list[dict]) -> tuple[list[dict], dict]:
    """Dedup + promo-tagging, each optional and individually fault-tolerant."""
    dstats = {"raw": len(mentions), "removed": 0, "final": len(mentions), "threshold": "n/a"}
    if deduplicate_with_stats:
        try:
            mentions, dstats = deduplicate_with_stats(mentions)
        except Exception as e:
            print(f"[dedup] failed for '{brand}' ({e}) — continuing with raw mentions.")

    if tag_promotional:
        try:
            mentions = tag_promotional(mentions)
        except Exception as e:
            print(f"[promo] failed for '{brand}' ({e}) — treating all mentions as non-promotional.")
            for m in mentions:
                m.setdefault("is_promotional", False)
    else:
        for m in mentions:
            m.setdefault("is_promotional", False)

    return mentions, dstats


def build_charts(brand_mentions, stats):
    charts = {}
    chart_builders = {
        "trend": lambda: report_module.chart_sentiment_trend(brand_mentions),
        "sov": lambda: report_module.chart_share_of_voice(stats["share_of_voice"]),
        "source": lambda: report_module.chart_source_breakdown(stats["source_counts"]),
        "sentiment": lambda: report_module.chart_sentiment_breakdown(
            {k: sum(1 for m in brand_mentions if m["sentiment_label"] == k) for k in ["positive", "negative", "neutral"]}
        ),
        "benchmark": lambda: report_module.chart_benchmark(
            stats.get("benchmark", {}), metric="weighted_sentiment_score", title="Weighted Sentiment — Benchmark"
        ),
        "sentiment_by_source": lambda: report_module.chart_sentiment_by_source(brand_mentions),
        "radar": lambda: report_module.chart_competitor_radar(stats.get("benchmark", {})),
        "pipeline": lambda: report_module.chart_pipeline_architecture(),
    }
    for name, builder in chart_builders.items():
        try:
            charts[name] = builder()
        except Exception as e:
            print(f"[charts] failed to build '{name}' chart ({e}) — omitting it from the report.")
    return charts


def safe_health_score(brand, recent, share_of_voice, spike_info):
    if not compute_health_score:
        return None
    try:
        return compute_health_score(brand, recent, share_of_voice, spike_info)
    except Exception as e:
        print(f"[health_score] failed for '{brand}' ({e}) — omitting health score from this report.")
        return None


def run(brand: str, competitors: list[str], days: int = 14, send_report: bool = False, case_study_report: bool = False):
    init_db()

    dedup_stats_by_brand = {}
    for b in [brand] + competitors:
        try:
            print(f"\n=== Collecting mentions for: {b} ===")
            mentions = collect_for_brand(b)
            mentions, dstats = process_brand_mentions(b, mentions)
            dedup_stats_by_brand[b] = dstats
            print(f"[dedup] {b}: raw={dstats['raw']} -> removed={dstats['removed']} -> final={dstats['final']} "
                  f"(similarity threshold {dstats['threshold']})")
            promo_count = sum(1 for m in mentions if m.get("is_promotional"))
            if promo_count:
                print(f"[promo] {b}: flagged {promo_count} promotional/ad mention(s), excluded from sentiment %")
            mentions = score_mentions(mentions)
            inserted = insert_mentions(mentions)
            print(f"[storage] inserted {inserted} new mentions for '{b}' (after dedup)")
        except Exception as e:
            print(f"[ERROR] Collection failed entirely for '{b}' — skipping this brand, continuing with the rest.")
            print(f"        {e}")
            traceback.print_exc()

    # Anomaly check + report data all use the same lookback window (--days), but the
    # baseline itself always looks back config.BASELINE_WINDOW_DAYS (default 30) regardless
    # of --days, so a short --days report window doesn't starve the anomaly detector.
    print(f"\n=== Checking for sentiment spike: {brand} (30-day rolling baseline) ===")
    baseline_lookback = max(days, config.BASELINE_WINDOW_DAYS + 1)
    baseline_mentions = fetch_mentions(brand, days=baseline_lookback)
    spike_info = detect_spike(baseline_mentions)
    print(spike_info)

    if spike_info.get("insufficient_baseline"):
        print(f"[anomaly] Not enough baseline history yet ({spike_info['prior_days_of_data']} prior day(s) of data, "
              f"need at least {config.MIN_BASELINE_DAYS}) — spike detection skipped until more days of data exist. "
              f"NOTE: the pipeline is DESIGNED for a {config.BASELINE_WINDOW_DAYS}-day rolling baseline; z-score/EWMA "
              f"cannot run meaningfully until enough daily runs have accumulated.")
    elif spike_info["is_spike"]:
        log_alert(
            brand,
            spike_info["today_count"],
            spike_info["baseline_mean"],
            spike_info["baseline_std"],
            f"Spike detected ({spike_info.get('method', 'combined')}): {spike_info['today_count']} negative mentions "
            f"(baseline mean {spike_info['baseline_mean']}, z-score {spike_info.get('z_score')}, "
            f"EWMA UCL {spike_info.get('ewma_ucl')})",
        )
        if not send_report and not case_study_report:
            send_crisis_alert(brand, spike_info)
    else:
        print("[anomaly] No spike detected — all normal.")

    # Report/dashboard data uses the requested --days window
    recent = fetch_mentions(brand, days=days)
    competitor_mentions = {c: fetch_mentions(c, days=days) for c in competitors}
    stats = report_module.compute_stats(brand, recent, competitor_mentions)
    stats["dedup_stats"] = dedup_stats_by_brand.get(brand, {})

    hs = safe_health_score(brand, recent, stats["share_of_voice"], spike_info)
    if hs:
        print(f"\n=== Brand Health Score: {hs['overall']}/100 ({hs['band']}) ===")
        print(f"    {hs['calculation_trace']}")

    if send_report:
        try:
            print(f"\n=== Building full report for: {brand} (lookback: {days} days) ===")
            charts = build_charts(recent, stats)
            html = report_module.build_full_report_html(brand, stats, charts, spike_info, health=hs)
            pdf_bytes = case_study.html_to_pdf(html)
            out_html = f"report_{brand.replace(' ', '_')}.html"
            out_pdf = f"report_{brand.replace(' ', '_')}.pdf"
            with open(out_html, "w", encoding="utf-8") as f:
                f.write(html)
            if pdf_bytes:
                with open(out_pdf, "wb") as f:
                    f.write(pdf_bytes)
                print(f"[report] Saved local copies: {out_html}, {out_pdf}")
            else:
                print(f"[report] Saved local copy: {out_html} (PDF generation failed/skipped — see warning above)")
            send_full_report(brand, html, pdf_bytes=pdf_bytes)
        except Exception as e:
            print(f"[ERROR] Full report generation/sending failed: {e}")
            traceback.print_exc()

    if case_study_report:
        try:
            print(f"\n=== Building case study report for: {brand} (lookback: {days} days) ===")
            topics_result = {"topics": {}, "engine": "unavailable"}
            if extract_topics:
                try:
                    print("[topics] modeling discussion themes...")
                    topics_result = extract_topics(recent, brand, competitors=competitors)
                    print(f"[topics] found {len(topics_result.get('topics', {}))} theme(s) "
                          f"(engine: {topics_result.get('engine')})")
                except Exception as e:
                    print(f"[topics] failed ({e}) — case study will note topics as unavailable.")

            entities_result = {}
            if extract_entities:
                try:
                    print("[ner] extracting named entities...")
                    entities_result = extract_entities(recent, brand, competitors=competitors)
                except Exception as e:
                    print(f"[ner] failed ({e}) — case study will note entities as unavailable.")

            charts = build_charts(recent, stats)
            html, pdf_bytes = case_study.build_case_study_report(
                brand, competitors, recent, competitor_mentions, stats, spike_info,
                topics_result=topics_result,
                entities_result=entities_result,
                sentiment_engine=_resolve_engine(),
                health=hs,
                charts=charts,
            )
            out_html = f"case_study_{brand.replace(' ', '_')}.html"
            out_pdf = f"case_study_{brand.replace(' ', '_')}.pdf"
            with open(out_html, "w", encoding="utf-8") as f:
                f.write(html)
            if pdf_bytes:
                with open(out_pdf, "wb") as f:
                    f.write(pdf_bytes)
                print(f"[case_study] Saved local copies: {out_html}, {out_pdf}")
            else:
                print(f"[case_study] Saved local copy: {out_html} (PDF generation failed/skipped — "
                      f"run `pip install xhtml2pdf` if you haven't)")
            send_case_study_report(brand, html, pdf_bytes=pdf_bytes)
        except Exception as e:
            print(f"[ERROR] Case study generation/sending failed: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--brand", required=True, help="Primary brand to track")
    parser.add_argument("--competitors", default="", help="Comma-separated competitor names")
    parser.add_argument("--days", type=int, default=14, help="Lookback window in days for report/dashboard data (default: 14). Anomaly baseline always uses config.BASELINE_WINDOW_DAYS (default 30) regardless of this.")
    parser.add_argument("--send-report", action="store_true", help="Email + save (HTML+PDF) a full report with charts after this run")
    parser.add_argument("--case-study", action="store_true", help="Email + save (HTML+PDF) a full case-study style report: Executive Summary, Health Score, Benchmarking, Topics, NER, Recommendations, sourced quotes, References")
    args = parser.parse_args()

    competitors = [c.strip() for c in args.competitors.split(",") if c.strip()]
    run(args.brand, competitors, days=args.days, send_report=args.send_report, case_study_report=args.case_study)
