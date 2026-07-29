# \# 🛡️ Brand Intel — Multi-Platform Brand Intelligence \& Crisis Alert System

# 

# A social-listening and brand-monitoring pipeline that collects brand mentions from \*\*7 free data sources\*\*, scores their sentiment with transformer models, benchmarks a brand against its competitors, detects sentiment "crisis" spikes automatically, and ships the results as an interactive dashboard and/or an emailed HTML/PDF report.

# 

# > Built as a hands-on exploration of what real social-listening infrastructure looks like — multi-source aggregation, dedup, NLP scoring, anomaly detection, and reporting — at a small, self-hostable scale. Not positioned as a competitor to commercial platforms (Brandwatch, Sprinklr, etc.).

# 

# \---

# 

# \## Table of Contents

# 

# \- \[Why this project](#why-this-project)

# \- \[Features](#features)

# \- \[How it works (pipeline flow)](#how-it-works-pipeline-flow)

# \- \[Models \& libraries used](#models--libraries-used)

# \- \[Project structure](#project-structure)

# \- \[Setup](#setup)

# \- \[Getting free API keys](#getting-free-api-keys)

# \- \[Usage](#usage)

# \- \[Running on Airflow (optional)](#running-on-airflow-optional)

# \- \[How anomaly (crisis) detection works](#how-anomaly-crisis-detection-works)

# \- \[Reliability notes](#reliability-notes)

# \- \[Scope \& limitations](#scope--limitations)

# \- \[License](#license)

# 

# \---

# 

# \## Why this project

# 

# Most social-listening tools are paid SaaS products with opaque scoring logic. This project rebuilds the core pipeline end-to-end with transparent, swappable, open-source pieces — so every number in the dashboard (sentiment %, share-of-voice, health score, "is this a crisis") can be traced back to a specific rule or model, and tuned.

# 

# \## Features

# 

# | Capability | Details |

# |---|---|

# | \*\*Multi-source scraping\*\* | Reddit (PRAW), NewsData.io, YouTube comments, DuckDuckGo web search, Bluesky, Finnhub (company news), GNews |

# | \*\*Deduplication\*\* | TF-IDF + cosine similarity collapses syndicated/near-duplicate news articles before they inflate mention counts (`dedup.py`) |

# | \*\*Sentiment scoring\*\* | FinBERT (financial/news text) + RoBERTa (social/informal text) via 🤗 Transformers, routed automatically by source; VADER available as a lightweight offline fallback (`sentiment.py`) |

# | \*\*Source-weighted sentiment\*\* | Trusted publishers (news wires, Finnhub) are weighted higher than low-signal sources in the overall score (`config.SOURCE\_TRUST\_WEIGHTS`) |

# | \*\*Topic modeling\*\* | LDA (scikit-learn, default) or BERTopic (optional) — surfaces \*what\* people are discussing, independent of tone (`topics.py`) |

# | \*\*Named Entity Recognition\*\* | spaCy extracts athletes/executives (PERSON), sponsors/competitors (ORG), and products/campaigns (PRODUCT) co-occurring with brand mentions (`ner.py`) |

# | \*\*Share-of-Voice \& competitor benchmarking\*\* | Mentions, SoV %, sentiment split, weighted sentiment, mention growth, and source diversity — full KPI set, not just raw counts (`report.py`) |

# | \*\*Brand Health Score\*\* | Single 0–100 index combining sentiment (40%), share-of-voice (25%), momentum (20%), and crisis risk (15%) (`health\_score.py`) |

# | \*\*Anomaly / crisis detection\*\* | Rolling 30-day baseline checked via z-score (single-day shocks) \*\*and\*\* EWMA control chart (slow multi-day drift) (`anomaly.py`) |

# | \*\*Automated email alerts\*\* | SMTP-based, fires when a spike is detected; full reports embed the Health Score and benchmark charts (`alerts.py`) |

# | \*\*Interactive dashboard\*\* | Streamlit app — source/sentiment filters, drill-down mention table, Health Score panel, competitor benchmarking, topic modeling, NER, live feed (`dashboard.py`) |

# | \*\*Orchestration\*\* | Optional Airflow DAG mirrors the CLI pipeline with a visual, parallelized task graph (`dags/brand\_intel\_dag.py`) |

# 

# \## How it works (pipeline flow)

# 

# ```

# &#x20;               ┌───────────────────────────────────────────┐

# &#x20;               │  1. EXTRACT (7 sources, parallelizable)    │

# &#x20;               │  Reddit · NewsData.io · YouTube · DDG      │

# &#x20;               │  Bluesky · Finnhub · GNews                 │

# &#x20;               └───────────────────┬─────────────────────────┘

# &#x20;                                   ▼

# &#x20;               ┌───────────────────────────────────────────┐

# &#x20;               │  2. TRANSFORM + LOAD                       │

# &#x20;               │  Dedup (TF-IDF cosine) → Promo-tagging     │

# &#x20;               │  → Sentiment (FinBERT/RoBERTa) → MongoDB   │

# &#x20;               └───────────────────┬─────────────────────────┘

# &#x20;                                   ▼

# &#x20;               ┌───────────────────────────────────────────┐

# &#x20;               │  3. ANALYZE (parallel)                     │

# &#x20;               │  Anomaly detection · Health Score           │

# &#x20;               │  Topic modeling (LDA/BERTopic) · NER        │

# &#x20;               └───────────────────┬─────────────────────────┘

# &#x20;                                   ▼

# &#x20;               ┌───────────────────────────────────────────┐

# &#x20;               │  4. OUTPUT                                 │

# &#x20;               │  Streamlit dashboard · Emailed HTML/PDF    │

# &#x20;               │  report · Case study · Crisis alert email  │

# &#x20;               └───────────────────────────────────────────┘

# ```

# 

# `run\_pipeline.py` runs this as a straightforward CLI script; `dags/brand\_intel\_dag.py` runs the exact same logic as a proper Airflow DAG if you want scheduling, retries, and a visual graph.

# 

# \## Models \& libraries used

# 

# | Task | Model / Method | Library |

# |---|---|---|

# | Sentiment (social/informal text) | `cardiffnlp/twitter-roberta-base-sentiment-latest` | 🤗 Transformers |

# | Sentiment (financial/news text) | `ProsusAI/finbert` | 🤗 Transformers |

# | Sentiment (offline fallback) | VADER lexicon | `vaderSentiment` |

# | Deduplication | TF-IDF vectorization + cosine similarity | `scikit-learn` |

# | Topic modeling (default) | Latent Dirichlet Allocation (LDA) | `scikit-learn` |

# | Topic modeling (optional upgrade) | BERTopic (sentence embeddings + UMAP + HDBSCAN) | `bertopic` |

# | Named Entity Recognition | `en\_core\_web\_sm` pipeline | `spaCy` |

# | Anomaly detection | Z-score test + EWMA control chart over a rolling baseline | `numpy` / `scipy` |

# | Storage | Document store for raw + enriched mentions | `MongoDB` via `pymongo` |

# | Dashboard | Interactive web UI | `Streamlit`, `Plotly` |

# | Reports | HTML → PDF email attachments | `xhtml2pdf` |

# | Orchestration (optional) | DAG-based scheduling | `Apache Airflow` |

# 

# All transformer models are downloaded once (\~500 MB total) and cached locally by HuggingFace on first run. On constrained hardware, set `SENTIMENT\_ENGINE=vader` in `.env` to skip the download entirely.

# 

# \## Project structure

# 

# ```

# brand\_intel/

# ├── config.py                  # Env-based config; every key is optional

# ├── storage.py                 # MongoDB storage layer

# ├── sentiment.py                # FinBERT + RoBERTa (+ VADER fallback) sentiment scoring

# ├── dedup.py                    # TF-IDF cosine-similarity deduplication

# ├── topics.py                   # LDA / BERTopic topic modeling

# ├── ner.py                      # spaCy-based Named Entity Recognition

# ├── health\_score.py             # Composite 0–100 Brand Health Score

# ├── anomaly.py                  # Z-score + EWMA crisis/spike detection

# ├── promo.py                    # Promotional-content tagging

# ├── report.py                   # KPI computation (SoV, benchmarking, growth, etc.)

# ├── case\_study.py               # Long-form case-study style report generation

# ├── alerts.py                   # SMTP email alerts + HTML/PDF report delivery

# ├── run\_pipeline.py             # Main CLI entrypoint — collect, score, store, alert

# ├── dashboard.py                # Streamlit dashboard

# ├── inspect\_data.py             # Utility script to inspect stored MongoDB data

# ├── dags/

# │   └── brand\_intel\_dag.py      # Optional Airflow DAG (same pipeline, visual graph)

# ├── scrapers/

# │   ├── reddit\_scraper.py

# │   ├── news\_scraper.py         # NewsData.io

# │   ├── youtube\_scraper.py

# │   ├── ddg\_scraper.py          # DuckDuckGo

# │   ├── bluesky\_scraper.py

# │   ├── finnhub\_scraper.py

# │   └── gnews\_scraper.py

# ├── sample\_reports/

# │   ├── report\_Nike.pdf

# │   └── case\_study\_Nike.pdf

# ├── requirements.txt

# └── .env.example

# ```

# 

# \## Setup

# 

# \*\*1. Install MongoDB Community Server + Compass\*\* (free, local, no cloud account needed):

# https://www.mongodb.com/try/download/community

# 

# Make sure the MongoDB service is running (it usually auto-starts after install). Compass — the GUI — lets you browse stored data by connecting to `mongodb://localhost:27017/` → database `brand\_intel` → collection `mentions`.

# 

# \*\*2. Install Python dependencies:\*\*

# 

# ```bash

# git clone https://github.com/Avi7738/brand-intel.git

# cd brand-intel

# pip install -r requirements.txt

# ```

# 

# \*\*3. Configure environment variables:\*\*

# 

# ```bash

# cp .env.example .env

# \# Fill in whichever free API keys you have — every source is optional,

# \# the pipeline simply skips sources with missing keys.

# ```

# 

# \*\*4. (Optional but recommended) Enable Named Entity Recognition:\*\*

# 

# ```bash

# python -m spacy download en\_core\_web\_sm

# ```

# 

# > The first pipeline run downloads FinBERT + RoBERTa (\~500 MB, one-time, cached by HuggingFace). On constrained hardware, set `SENTIMENT\_ENGINE=vader` in `.env` to use the lightweight lexicon model instead — the rest of the pipeline works unchanged, just with a less nuanced sentiment signal.

# 

# \## Getting free API keys

# 

# | Source | Where to get it | Free tier |

# |---|---|---|

# | Reddit | \[reddit.com/prefs/apps](https://www.reddit.com/prefs/apps) (create a "script" app) | Generous rate limit |

# | NewsData.io | \[newsdata.io](https://newsdata.io) | \~200 requests/day |

# | YouTube Data API v3 | \[console.cloud.google.com](https://console.cloud.google.com) | 10,000 units/day |

# | DuckDuckGo search | None needed | Unlimited (unofficial) |

# | Bluesky | \[bsky.app](https://bsky.app) → Settings → App Passwords | Unlimited, no approval needed |

# | Finnhub | \[finnhub.io](https://finnhub.io) | Free tier; needs a stock ticker (see `BRAND\_TICKER\_MAP` in `config.py`) |

# | GNews | \[gnews.io](https://gnews.io) | \~100 requests/day |

# 

# \## Usage

# 

# \*\*Run the pipeline\*\* to collect, score, and store mentions:

# 

# ```bash

# python run\_pipeline.py --brand "Nike" --competitors "Adidas,Puma"

# ```

# 

# \*\*CLI flags:\*\*

# 

# | Flag | Description |

# |---|---|

# | `--brand` | Primary brand to track (required) |

# | `--competitors` | Comma-separated competitor names |

# | `--days` | Lookback window in days for reports/dashboard (default 14). Anomaly baseline always uses the 30-day rolling window regardless of this. |

# | `--send-report` | Email + save (HTML + PDF) a full report with charts |

# | `--case-study` | Email + save a full case-study report: Executive Summary, Health Score, Benchmarking, Topics, NER, Recommendations, sourced quotes, References |

# 

# \*\*Example — full report with a wider lookback window:\*\*

# 

# ```bash

# python run\_pipeline.py --brand "Nike" --competitors "Adidas,Puma" --days 30 --send-report

# ```

# 

# This emails: total mentions, sentiment %, share-of-voice table + pie chart, sentiment trend line chart, sentiment breakdown bar chart, mentions-by-source table + bar chart, plus crisis status if a spike was detected.

# 

# > Note: using `--send-report` or `--case-study` sends \*\*one\*\* email (the full report/case-study); the separate quick "Crisis Alert" text email is skipped since crisis status is already shown inline.

# 

# \*\*Launch the dashboard:\*\*

# 

# ```bash

# streamlit run dashboard.py

# ```

# 

# Run the pipeline daily (via cron or Airflow) to build a real trend over time — the anomaly detector needs a few days of baseline data to be meaningful.

# 

# \## Running on Airflow (optional)

# 

# `dags/brand\_intel\_dag.py` runs the exact same pipeline as `run\_pipeline.py`, but as a real Airflow DAG with a visual graph: \*\*Extract\*\* (7 parallel tasks, one per source) → \*\*Transform + Load\*\* (dedup, promo-tag, sentiment, MongoDB insert) → \*\*Analyze\*\* (anomaly, health score, topics, NER — parallel) → \*\*Output\*\* (full report, case study — parallel).

# 

# Copy the whole project folder (including `dags/brand\_intel\_dag.py`) into your Airflow DAGs folder (default `\~/airflow/dags/`). If Airflow isn't set up yet:

# 

# ```bash

# pip install apache-airflow

# airflow db init

# airflow users create --username admin --password admin --firstname A --lastname B --role Admin --email a@a.com

# airflow standalone

# ```

# 

# Open the printed URL (usually `http://localhost:8080`), find `brand\_intelligence\_pipeline` in the DAG list, and trigger it. Brand/competitors are read from Airflow Variables `brand\_intel\_brand` / `brand\_intel\_competitors` (set under Admin → Variables; defaults to Nike / Adidas,Puma).

# 

# \## How anomaly (crisis) detection works

# 

# For each day, negative mentions are counted. A rolling \*\*30-day\*\* baseline (mean + standard deviation) is computed from prior days. A spike is flagged when either:

# 

# \- \*\*Z-score test:\*\* today's negative count exceeds `mean + k × std` (default `k = 2`) — catches sudden single-day shocks.

# \- \*\*EWMA control chart:\*\* an exponentially weighted moving average drifts beyond its control limits — catches slower, multi-day negative drift a simple z-score would miss.

# 

# A spike is only ever flagged once at least `MIN\_BASELINE\_DAYS` (default 2) of prior data exists — otherwise the first day of data has a baseline mean of 0, and even a single negative mention would falsely look like a crisis. Run the pipeline daily for a few days before relying on alerts.

# 

# This dual-method approach is simple, explainable, and tunable — a deliberate trade-off against a full ML-based anomaly model (e.g. Prophet), which is available as a drop-in optional upgrade.

# 

# \## Reliability notes

# 

# \- \*\*Chart images in emails:\*\* `alerts.py` converts every chart from a base64 `data:` URI into a proper `cid:` inline attachment before sending, since Gmail/Outlook frequently strip `data:` URIs from HTML bodies. This makes charts render consistently in both `--send-report` and `--case-study` emails.

# \- \*\*PDF attachments:\*\* both report types generate and attach a real `.pdf` (via `xhtml2pdf`, pure Python, no system dependencies) alongside the HTML email, and save local `.html`/`.pdf` copies in the project folder.

# \- \*\*Robustness across brands:\*\* every optional enrichment step (dedup, promo-tagging, topic modeling, NER, health score, chart building) is individually try/except-guarded in `run\_pipeline.py`. A missing dependency or an unexpected error for one brand degrades that specific feature gracefully instead of crashing the whole run.

# \- \*\*MongoDB Compass counts vs. the dashboard:\*\* Compass shows the \*entire\* `mentions` collection — every brand, every run, all time. The dashboard only shows the brand(s) and lookback window selected in the sidebar. To match numbers, filter Compass by `{"brand": "YourBrand"}` and compare against the same date range.

# 

# \## Sample outputs

# 

# Real reports generated by this pipeline (unedited, straight from `--send-report` / `--case-study`) are included in \[`sample\_reports/`](sample\_reports/) so you can see the actual output before running anything yourself:

# 

# | File | What it shows |

# |---|---|

# | \[`sample\_reports/report\_Nike.pdf`](sample\_reports/report\_Nike.pdf) | A standard `--send-report` output for \*\*Nike\*\* vs Adidas/Puma — Brand Health Score, share-of-voice pie chart, sentiment trend, sentiment breakdown, mentions-by-source, competitor benchmark bar chart, and competitor radar chart. |

# | \[`sample\_reports/case\_study\_Nike.pdf`](sample\_reports/case\_study\_Nike.pdf) | A full `--case-study` output — 16 sections including Executive Summary, full Brand Health Score calculation breakdown, deduplication funnel, competitive benchmarking, weighted-sentiment math, promotional-content filtering, topic modeling, NER, sourced positive/negative quotes, business-impact recommendations, and a references list of every source URL used. |

# 

# These illustrate why the pipeline flags data as "provisional" until enough daily runs accumulate (both samples note their baseline is younger than the full 30-day design window) — the report is transparent about its own confidence level rather than presenting early data as definitive.

# 

# \## Scope \& limitations

# 

# \- Twitter/X is intentionally excluded — its free API tier no longer supports meaningful read access.

# \- No platform's Terms of Service is violated: Reddit, YouTube, and NewsData.io are used via their official APIs; DuckDuckGo search is used only as a supplementary, low-volume source.

# \- This is a learning/portfolio-scale project, not built or tested for production-grade throughput.

# 

# \## License

# 

# This project is provided as-is for educational and portfolio purposes. Add a `LICENSE` file (MIT is a common, permissive choice) if you plan to accept external contributions.

# 

# \---

# 

# <p align="center">Built with Python, Streamlit, MongoDB, and open-source NLP models.</p>

