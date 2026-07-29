"""
Airflow DAG for the Brand Intelligence pipeline.

This gives you a real Airflow graph view with 5 stages:

    EXTRACT (7 parallel tasks, one per source)
        -> TRANSFORM (dedup -> promo-tag -> sentiment score)
        -> LOAD (insert into MongoDB)
        -> ANALYZE (anomaly detection, health score, topics, NER — run in parallel)
        -> OUTPUT (full report, case study — run in parallel)

INSTALL / SETUP
---------------
1. Copy this file into your Airflow DAGs folder:
   - if AIRFLOW_HOME isn't set, Airflow defaults to ~/airflow
   - copy this file to  ~/airflow/dags/brand_intel_dag.py
   - IMPORTANT: also copy (or symlink) the rest of this project's .py files
     (config.py, storage.py, sentiment.py, dedup.py, promo.py, anomaly.py,
     health_score.py, topics.py, ner.py, report.py, case_study.py, alerts.py,
     the scrapers/ folder, and your .env) into that same DAGs folder, since this
     DAG imports them directly. Simplest: copy this whole project folder into
     ~/airflow/dags/brand_intel/ and this file will still work as long as it's
     somewhere Airflow scans for DAGs.

2. If Airflow "isn't running" for you: the most common cause is it was never
   initialized. From a terminal:
       pip install apache-airflow
       airflow db init
       airflow users create --username admin --password admin --firstname A --lastname B --role Admin --email a@a.com
       airflow standalone
   `airflow standalone` starts the scheduler + webserver together and prints a
   login URL (usually http://localhost:8080) — use that to see this DAG's graph.

3. Set which brand/competitors to track via Airflow Variables (Admin -> Variables
   in the UI), or it falls back to the defaults below:
       brand_intel_brand        = Nike
       brand_intel_competitors  = Adidas,Puma

CONFIG NOTE: this DAG calls the exact same modules as run_pipeline.py — it's not
a separate reimplementation, so anything you fix in those files is reflected here
automatically. Nothing about the underlying pipeline changes by using Airflow
instead of the CLI; this file only adds *scheduling + a visual graph* on top.
"""
from datetime import datetime, timedelta
import sys
import os

# Make sure the pipeline modules are importable regardless of where Airflow
# actually loaded this DAG file from.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.task_group import TaskGroup
from airflow.models import Variable

default_args = {
    "owner": "brand-intel",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def _get_brand_and_competitors():
    brand = Variable.get("brand_intel_brand", default_var="Nike")
    competitors_raw = Variable.get("brand_intel_competitors", default_var="Adidas,Puma")
    competitors = [c.strip() for c in competitors_raw.split(",") if c.strip()]
    return brand, competitors


# ---------------------------------------------------------------------------
# EXTRACT — one task per source, each independently try/except-guarded inside
# its own scraper module already (missing API key, rate limit, network error
# all just return an empty list for that source rather than failing the task).
# ---------------------------------------------------------------------------

def _extract_source(source_name: str, fetch_fn, **context):
    brand, competitors = _get_brand_and_competitors()
    results = {}
    for b in [brand] + competitors:
        try:
            results[b] = fetch_fn(b)
        except Exception as e:
            print(f"[{source_name}] unexpected error for '{b}': {e}")
            results[b] = []
    context["ti"].xcom_push(key=source_name, value=results)


def extract_news(**context):
    from scrapers import news_scraper
    _extract_source("news", news_scraper.fetch, **context)


def extract_gnews(**context):
    from scrapers import gnews_scraper
    _extract_source("gnews", gnews_scraper.fetch, **context)


def extract_youtube(**context):
    from scrapers import youtube_scraper
    _extract_source("youtube", youtube_scraper.fetch, **context)


def extract_bluesky(**context):
    from scrapers import bluesky_scraper
    _extract_source("bluesky", bluesky_scraper.fetch, **context)


def extract_finnhub(**context):
    from scrapers import finnhub_scraper
    _extract_source("finnhub", finnhub_scraper.fetch, **context)


def extract_reddit(**context):
    from scrapers import reddit_scraper
    _extract_source("reddit", reddit_scraper.fetch, **context)


def extract_duckduckgo(**context):
    from scrapers import ddg_scraper
    _extract_source("duckduckgo", ddg_scraper.fetch, **context)


EXTRACT_TASKS = [
    ("extract_news", extract_news),
    ("extract_gnews", extract_gnews),
    ("extract_youtube", extract_youtube),
    ("extract_bluesky", extract_bluesky),
    ("extract_finnhub", extract_finnhub),
    ("extract_reddit", extract_reddit),
    ("extract_duckduckgo", extract_duckduckgo),
]
EXTRACT_SOURCE_NAMES = [name.replace("extract_", "") for name, _ in EXTRACT_TASKS]


# ---------------------------------------------------------------------------
# TRANSFORM — combine every source's output, dedupe, tag promotional content,
# score sentiment. One task per brand+competitor so the graph shows exactly
# what's happening, not one opaque blob.
# ---------------------------------------------------------------------------

def transform_and_load(**context):
    """Combined transform+load in one task per this DAG's simplicity — pulls every
    extract task's XCom, merges per brand, then dedups/tags/scores/stores. (Kept
    as one task rather than N parallel ones because MongoDB inserts should be
    sequential per brand to keep the dedup unique-index logic correct.)"""
    from dedup import deduplicate_with_stats
    from promo import tag_promotional
    from sentiment import score_mentions
    from storage import init_db, insert_mentions

    ti = context["ti"]
    brand, competitors = _get_brand_and_competitors()
    init_db()

    for b in [brand] + competitors:
        merged = []
        for source_name in EXTRACT_SOURCE_NAMES:
            task_id = f"extract.extract_{source_name}"
            source_results = ti.xcom_pull(task_ids=task_id, key=source_name) or {}
            merged += source_results.get(b, [])

        try:
            merged, dstats = deduplicate_with_stats(merged)
        except Exception as e:
            print(f"[transform] dedup failed for '{b}': {e}")
        try:
            merged = tag_promotional(merged)
        except Exception as e:
            print(f"[transform] promo-tagging failed for '{b}': {e}")
            for m in merged:
                m.setdefault("is_promotional", False)

        merged = score_mentions(merged)
        inserted = insert_mentions(merged)
        print(f"[load] '{b}': inserted {inserted} new mention(s) into MongoDB")


# ---------------------------------------------------------------------------
# ANALYZE — anomaly detection, brand health score, topic modeling, NER. All run
# in parallel since they only READ from MongoDB (already-loaded data), not from
# each other.
# ---------------------------------------------------------------------------

def analyze_anomaly(**context):
    from storage import fetch_mentions, log_alert
    from anomaly import detect_spike
    import config
    brand, competitors = _get_brand_and_competitors()
    mentions = fetch_mentions(brand, days=max(14, config.BASELINE_WINDOW_DAYS + 1))
    spike_info = detect_spike(mentions)
    print(f"[analyze:anomaly] {brand}: {spike_info}")
    if spike_info.get("is_spike"):
        log_alert(brand, spike_info["today_count"], spike_info["baseline_mean"],
                   spike_info["baseline_std"], f"Spike detected via Airflow DAG run: {spike_info}")
    context["ti"].xcom_push(key="spike_info", value=spike_info)


def analyze_health_score(**context):
    from storage import fetch_mentions
    from report import compute_stats
    from health_score import compute_health_score
    ti = context["ti"]
    brand, competitors = _get_brand_and_competitors()
    recent = fetch_mentions(brand, days=14)
    competitor_mentions = {c: fetch_mentions(c, days=14) for c in competitors}
    stats = compute_stats(brand, recent, competitor_mentions)
    spike_info = ti.xcom_pull(task_ids="analyze.analyze_anomaly", key="spike_info")
    health = compute_health_score(brand, recent, stats["share_of_voice"], spike_info)
    print(f"[analyze:health_score] {brand}: {health['overall']}/100 ({health['band']})")
    ti.xcom_push(key="stats", value=stats)
    ti.xcom_push(key="health", value=health)


def analyze_topics(**context):
    from storage import fetch_mentions
    from topics import extract_topics
    brand, competitors = _get_brand_and_competitors()
    recent = fetch_mentions(brand, days=14)
    try:
        result = extract_topics(recent, brand, competitors=competitors)
        print(f"[analyze:topics] {brand}: {len(result.get('topics', {}))} theme(s) found")
    except Exception as e:
        print(f"[analyze:topics] failed: {e}")
        result = {"topics": {}, "engine": "unavailable"}
    context["ti"].xcom_push(key="topics_result", value=result)


def analyze_ner(**context):
    from storage import fetch_mentions
    from ner import extract_entities
    brand, competitors = _get_brand_and_competitors()
    recent = fetch_mentions(brand, days=14)
    try:
        result = extract_entities(recent, brand, competitors=competitors)
        print(f"[analyze:ner] {brand}: entities extracted")
    except Exception as e:
        print(f"[analyze:ner] failed: {e}")
        result = {}
    context["ti"].xcom_push(key="entities_result", value=result)


# ---------------------------------------------------------------------------
# OUTPUT — build + email the full report and the case study. Both run in
# parallel since they're independent deliverables built from the same analyze
# results.
# ---------------------------------------------------------------------------

def output_full_report(**context):
    from storage import fetch_mentions
    import report as report_module
    import case_study
    from alerts import send_full_report
    ti = context["ti"]
    brand, competitors = _get_brand_and_competitors()
    recent = fetch_mentions(brand, days=14)
    stats = ti.xcom_pull(task_ids="analyze.analyze_health_score", key="stats")
    health = ti.xcom_pull(task_ids="analyze.analyze_health_score", key="health")
    spike_info = ti.xcom_pull(task_ids="analyze.analyze_anomaly", key="spike_info")

    charts = {}
    for name, builder in [
        ("trend", lambda: report_module.chart_sentiment_trend(recent)),
        ("sov", lambda: report_module.chart_share_of_voice(stats["share_of_voice"])),
        ("source", lambda: report_module.chart_source_breakdown(stats["source_counts"])),
        ("sentiment", lambda: report_module.chart_sentiment_breakdown(
            {k: sum(1 for m in recent if m["sentiment_label"] == k) for k in ["positive", "negative", "neutral"]})),
        ("benchmark", lambda: report_module.chart_benchmark(stats.get("benchmark", {}), metric="weighted_sentiment_score", title="Weighted Sentiment")),
        ("sentiment_by_source", lambda: report_module.chart_sentiment_by_source(recent)),
        ("radar", lambda: report_module.chart_competitor_radar(stats.get("benchmark", {}))),
        ("pipeline", lambda: report_module.chart_pipeline_architecture()),
    ]:
        try:
            charts[name] = builder()
        except Exception as e:
            print(f"[output:report] chart '{name}' failed: {e}")

    html = report_module.build_full_report_html(brand, stats, charts, spike_info, health=health)
    pdf_bytes = case_study.html_to_pdf(html)
    send_full_report(brand, html, pdf_bytes=pdf_bytes)
    print(f"[output:report] Full report sent for '{brand}'")


def output_case_study(**context):
    from storage import fetch_mentions
    import report as report_module
    import case_study
    from alerts import send_case_study_report
    from sentiment import _resolve_engine
    ti = context["ti"]
    brand, competitors = _get_brand_and_competitors()
    recent = fetch_mentions(brand, days=14)
    competitor_mentions = {c: fetch_mentions(c, days=14) for c in competitors}
    stats = ti.xcom_pull(task_ids="analyze.analyze_health_score", key="stats")
    health = ti.xcom_pull(task_ids="analyze.analyze_health_score", key="health")
    spike_info = ti.xcom_pull(task_ids="analyze.analyze_anomaly", key="spike_info")
    topics_result = ti.xcom_pull(task_ids="analyze.analyze_topics", key="topics_result") or {"topics": {}, "engine": "unavailable"}
    entities_result = ti.xcom_pull(task_ids="analyze.analyze_ner", key="entities_result") or {}

    charts = {}
    for name, builder in [
        ("trend", lambda: report_module.chart_sentiment_trend(recent)),
        ("sov", lambda: report_module.chart_share_of_voice(stats["share_of_voice"])),
        ("source", lambda: report_module.chart_source_breakdown(stats["source_counts"])),
        ("sentiment", lambda: report_module.chart_sentiment_breakdown(
            {k: sum(1 for m in recent if m["sentiment_label"] == k) for k in ["positive", "negative", "neutral"]})),
        ("benchmark", lambda: report_module.chart_benchmark(stats.get("benchmark", {}), metric="weighted_sentiment_score", title="Weighted Sentiment")),
        ("sentiment_by_source", lambda: report_module.chart_sentiment_by_source(recent)),
        ("radar", lambda: report_module.chart_competitor_radar(stats.get("benchmark", {}))),
        ("pipeline", lambda: report_module.chart_pipeline_architecture()),
    ]:
        try:
            charts[name] = builder()
        except Exception as e:
            print(f"[output:case_study] chart '{name}' failed: {e}")

    html, pdf_bytes = case_study.build_case_study_report(
        brand, competitors, recent, competitor_mentions, stats, spike_info,
        topics_result=topics_result, entities_result=entities_result,
        sentiment_engine=_resolve_engine(), health=health, charts=charts,
    )
    send_case_study_report(brand, html, pdf_bytes=pdf_bytes)
    print(f"[output:case_study] Case study sent for '{brand}'")


# ---------------------------------------------------------------------------
# DAG definition
# ---------------------------------------------------------------------------

with DAG(
    dag_id="brand_intelligence_pipeline",
    description="Extract (7 sources) -> Transform -> Load (MongoDB) -> Analyze -> Output",
    default_args=default_args,
    schedule_interval="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["brand-intelligence"],
) as dag:

    with TaskGroup("extract") as extract_group:
        extract_operators = [
            PythonOperator(task_id=name, python_callable=fn)
            for name, fn in EXTRACT_TASKS
        ]

    transform_load_task = PythonOperator(
        task_id="transform_load",
        python_callable=transform_and_load,
    )

    with TaskGroup("analyze") as analyze_group:
        analyze_anomaly_task = PythonOperator(task_id="analyze_anomaly", python_callable=analyze_anomaly)
        analyze_health_task = PythonOperator(task_id="analyze_health_score", python_callable=analyze_health_score)
        analyze_topics_task = PythonOperator(task_id="analyze_topics", python_callable=analyze_topics)
        analyze_ner_task = PythonOperator(task_id="analyze_ner", python_callable=analyze_ner)
        # health score needs spike_info from anomaly first
        analyze_anomaly_task >> analyze_health_task

    with TaskGroup("output") as output_group:
        output_report_task = PythonOperator(task_id="output_full_report", python_callable=output_full_report)
        output_case_study_task = PythonOperator(task_id="output_case_study", python_callable=output_case_study)

    extract_group >> transform_load_task >> analyze_group >> output_group
