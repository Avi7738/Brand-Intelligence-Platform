# Multi-Platform Brand Intelligence & Crisis Alert System

A mini social-listening pipeline: collects brand mentions from multiple **free**
sources, scores sentiment, compares against competitors (share-of-voice), and
sends an automated email alert if negative sentiment spikes unexpectedly.

> Built to understand social-listening infra challenges (multi-source
> aggregation, sentiment scoring, anomaly detection) at a small scale — not as
> a competitor to any commercial platform.

## Features

- **Multi-source scraping** — Reddit (PRAW), NewsData.io, YouTube comments, DuckDuckGo web search, Bluesky, Finnhub (company news), GNews
- **Deduplication** — TF-IDF cosine similarity collapses syndicated/near-duplicate news articles before they inflate mention counts (`dedup.py`)
- **Sentiment scoring** — FinBERT (financial/news text) + RoBERTa (social/informal text) via HuggingFace transformers, routed by source; VADER available as an offline fallback (`sentiment.py`, `SENTIMENT_ENGINE` in `.env`)
- **Source-weighted sentiment** — trusted publishers (news wires, Finnhub) count for more than low-signal sources in the overall score (`config.SOURCE_TRUST_WEIGHTS`)
- **Topic modeling** — LDA (scikit-learn, default) or BERTopic (optional) surfaces what people are actually discussing, independent of tone (`topics.py`)
- **Named Entity Recognition** — spaCy pulls out athletes/executives (PERSON), sponsors/competitors (ORG), and products/campaigns (PRODUCT) co-occurring with the brand (`ner.py`)
- **Share-of-Voice & full competitor benchmarking** — every KPI (mentions, SoV, sentiment split, weighted sentiment, mention growth, source diversity), not just raw mention count (`report.compute_stats`)
- **Brand Health Score** — single 0-100 index combining sentiment (40%), share-of-voice (25%), momentum (20%), and crisis risk (15%) (`health_score.py`)
- **Anomaly/crisis detection** — rolling **30-day** baseline checked with both a z-score test (single-day shocks) and an EWMA control chart (slow multi-day drift) (`anomaly.py`)
- **Automated email alerts** — SMTP, sent when a spike is detected, with Health Score + benchmark chart embedded in full reports
- **Interactive dashboard** — Streamlit, with source/sentiment filters, drill-down mention table, Health Score panel, competitor benchmarking, topic modeling, NER, and a live mentions feed

## Running via Airflow (optional — CLI works fine without this)

`dags/brand_intel_dag.py` runs the exact same pipeline as `run_pipeline.py`, but as
a real Airflow DAG with a visual graph: **Extract** (7 parallel tasks, one per
source) → **Transform+Load** (dedup, promo-tag, sentiment, MongoDB insert) →
**Analyze** (anomaly, health score, topics, NER — parallel) → **Output** (full
report, case study — parallel).

Setup: copy this whole project folder (including `dags/brand_intel_dag.py`) into
your Airflow DAGs folder (default `~/airflow/dags/`). If Airflow isn't running at
all yet:
```bash
pip install apache-airflow
airflow db init
airflow users create --username admin --password admin --firstname A --lastname B --role Admin --email a@a.com
airflow standalone
```
Then open the printed URL (usually `http://localhost:8080`), find
`brand_intelligence_pipeline` in the DAG list, and trigger it — brand/competitors
are read from Airflow Variables `brand_intel_brand` / `brand_intel_competitors`
(set them under Admin → Variables, or it defaults to Nike/Adidas,Puma).

## Setup

**1. Install MongoDB Community Server + Compass (free, local, no cloud account needed):**
https://www.mongodb.com/try/download/community — install and make sure the MongoDB service is running (it usually starts automatically after install on Windows).

MongoDB Compass (the GUI) is usually bundled with the installer — use it to visually browse your data anytime by connecting to `mongodb://localhost:27017/`, then opening database `brand_intel` -> collection `mentions`.

**2. Install Python dependencies and configure:**

```bash
pip install -r requirements.txt
cp .env.example .env
# fill in whichever free API keys you have — every source is optional,
# the pipeline just skips sources with missing keys

# Optional but recommended — enables NER (athletes/execs/products):
python -m spacy download en_core_web_sm
```

The first pipeline run will download the FinBERT and RoBERTa sentiment models
(~500MB total, one-time, cached locally by HuggingFace). If you're on constrained
hardware or don't want the download, set `SENTIMENT_ENGINE=vader` in `.env` to use
the original lightweight lexicon model instead — everything else in the pipeline
still works, just with a less accurate sentiment signal.

### Getting free API keys

| Source | Where to get it | Free tier |
|---|---|---|
| Reddit | https://www.reddit.com/prefs/apps (create "script" app) | Generous rate limit |
| NewsData.io | https://newsdata.io | ~200 requests/day |
| YouTube Data API v3 | https://console.cloud.google.com | 10,000 units/day |
| DuckDuckGo search | none needed | unlimited (unofficial) |
| Bluesky | https://bsky.app (Settings -> App Passwords) | unlimited, no approval needed |
| Finnhub | https://finnhub.io | free tier, needs stock ticker (see `BRAND_TICKER_MAP` in `config.py`) |
| GNews | https://gnews.io | ~100 requests/day |

## Usage

**1. Run the pipeline** to collect and store mentions:

```bash
python run_pipeline.py --brand "Nike" --competitors "Adidas,Puma"
```

Use `--days N` to control the lookback window used for anomaly detection AND for
email reports (default 14). This keeps the CLI, dashboard, and emailed reports all
looking at the same window when you set it consistently:

```bash
python run_pipeline.py --brand "Nike" --competitors "Adidas,Puma" --days 30 --send-report
```

**2. Get a full HTML report by email** (stats + charts, same data as the dashboard) — add `--send-report`:

```bash
python run_pipeline.py --brand "Nike" --competitors "Adidas,Puma" --send-report
```

This emails a report with: total mentions, sentiment %, share-of-voice table + pie
chart, sentiment trend line chart, sentiment breakdown bar chart, and mentions-by-source
table + bar chart — plus the crisis status if a spike was detected. Note: when
`--send-report` or `--case-study` is used, the separate quick "Crisis Alert" text
email is skipped (crisis status is already shown inline in these reports) — you'll
only get one email, not two.

**3. Launch the dashboard:**

```bash
streamlit run dashboard.py
```

Run the pipeline daily (e.g. via cron or Airflow) to build up a real trend over time —
the anomaly detector needs a few days of baseline data to be meaningful.

## Project structure

```
brand_intel/
├── config.py            # env-based config, all keys optional
├── storage.py            # MongoDB storage layer (view data in MongoDB Compass)
├── sentiment.py           # VADER sentiment scoring
├── anomaly.py             # spike/crisis detection logic
├── alerts.py              # SMTP email alerts
├── run_pipeline.py        # main entrypoint — collect, score, store, alert
├── dashboard.py            # Streamlit dashboard
├── scrapers/
│   ├── reddit_scraper.py
│   ├── news_scraper.py
│   ├── youtube_scraper.py
│   ├── ddg_scraper.py
│   ├── bluesky_scraper.py
│   ├── finnhub_scraper.py
│   └── gnews_scraper.py
├── requirements.txt
└── .env.example
```

## How anomaly detection works

For each day, count negative mentions. Take the mean and standard deviation of
the last N days (default 7) as a baseline. If today's negative count exceeds
`mean + k * std` (default k=2), it's flagged as a spike and an email alert
fires. Simple, explainable, and easy to tune — a good talking point for
interviews on trade-offs vs a full ML anomaly model.

A spike is only ever flagged once there's at least `MIN_BASELINE_DAYS` (default 2)
of prior data — without this, the very first day of data has a baseline mean of 0,
so even a single negative mention would falsely look like a "crisis spike". Run the
pipeline daily for a few days to build up a real baseline before relying on alerts.

## Reliability notes (email images + PDFs)

- **Chart images in emails**: `alerts.py` automatically converts every chart from a
  base64 `data:` URI into a proper `cid:` inline attachment before sending. Gmail and
  Outlook frequently strip `data:` URIs from HTML email bodies (their image proxies
  need a real attachment, not an inline data blob) — `cid:` is the standard, reliable
  way to inline images in email, so charts now show up consistently in both
  `--send-report` and `--case-study` emails.
- **PDF attachments**: both `--send-report` and `--case-study` now generate and attach
  a real `.pdf` (via `xhtml2pdf`, pure Python, no system dependencies) alongside the
  HTML email, and also save local `.html`/`.pdf` copies in the project folder. Make
  sure `xhtml2pdf` is installed (`pip install -r requirements.txt` covers it) — if it's
  missing, the pipeline still runs and emails/saves the HTML version, just without a PDF.
- **Robustness across brands**: every optional enrichment step (dedup, promo-tagging,
  topic modeling, NER, health score, chart building) is individually try/except-guarded
  in `run_pipeline.py`. A missing dependency (e.g. spaCy's model not downloaded) or an
  unexpected error for one brand degrades that specific feature gracefully instead of
  crashing the whole run — safe to point this at any brand name without babysitting it.

## Note on MongoDB Compass counts vs the dashboard

MongoDB Compass shows the *entire* `mentions` collection — every brand, every test
run, all time. The dashboard only shows the specific brand(s) you typed in the
sidebar, within the lookback window you selected. To match numbers, filter Compass
by `{"brand": "YourBrand"}` and compare against the same day range.

## Notes on scope

- Twitter/X is intentionally excluded — its free API tier no longer supports
  meaningful read access.
- No platform's Terms of Service are scraped in violation — Reddit, YouTube,
  and NewsData.io are used via their official APIs; DuckDuckGo search is used
  as a supplementary, low-volume source.
