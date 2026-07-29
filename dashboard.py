"""
Streamlit dashboard — Brand Health Score, Share-of-Voice, sentiment trend with
filters and drill-down, competitor benchmarking across every KPI, discussion
themes (topic modeling), named entities, and 30-day rolling anomaly status.

Run with: streamlit run dashboard.py
"""
import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime

from storage import init_db, fetch_mentions
from anomaly import detect_spike
from health_score import compute_health_score
import report as report_module
from topics import extract_topics
from ner import extract_entities
from promo import tag_promotional
import config

st.set_page_config(page_title="Brand Intelligence Dashboard", layout="wide")
init_db()

st.title("Multi-Platform Brand Intelligence & Crisis Alert Dashboard")
st.caption("Tracks brand mentions across Reddit, News, YouTube, Bluesky & Web — FinBERT/RoBERTa "
           "sentiment, topic modeling, NER, 30-day anomaly detection, and full competitor benchmarking.")

with st.sidebar:
    st.header("Settings")
    brand = st.text_input("Primary brand", value="Nike")
    competitors_input = st.text_input("Competitors (comma-separated)", value="Adidas, Puma")
    days = st.slider("Lookback window (days)", 1, 60, 30)
    st.markdown("---")
    st.subheader("Filters")
    source_filter = st.multiselect(
        "Sources", options=["news", "reddit", "youtube", "ddg", "bluesky", "finnhub", "gnews"], default=[]
    )
    sentiment_filter = st.multiselect(
        "Sentiment", options=["positive", "negative", "neutral"], default=[]
    )
    st.markdown("---")
    st.caption("Run `python run_pipeline.py --brand ... --competitors ...` first to populate data.")

competitors = [c.strip() for c in competitors_input.split(",") if c.strip()]
all_brands = [brand] + competitors

# --- Load data ---
brand_data = {b: fetch_mentions(b, days=days) for b in all_brands}

primary_mentions = brand_data.get(brand, [])
if not primary_mentions:
    st.warning(f"No data found for '{brand}' yet. Run the pipeline first: `python run_pipeline.py --brand \"{brand}\" --competitors \"{competitors_input}\"`")
    st.stop()


def apply_filters(mentions):
    filtered = mentions
    if source_filter:
        filtered = [m for m in filtered if m.get("source") in source_filter]
    if sentiment_filter:
        filtered = [m for m in filtered if m.get("sentiment_label") in sentiment_filter]
    return filtered


primary_filtered = apply_filters(primary_mentions)
# Legacy mentions stored before promo.py existed won't have 'is_promotional' set yet — detect it now.
for _b, _mentions in brand_data.items():
    legacy = [m for m in _mentions if "is_promotional" not in m]
    if legacy:
        tag_promotional(legacy)

stats = report_module.compute_stats(brand, primary_filtered, {c: apply_filters(brand_data.get(c, [])) for c in competitors})
spike_info = detect_spike(primary_mentions)  # anomaly always uses unfiltered 30-day baseline
health = compute_health_score(brand, primary_filtered, stats["share_of_voice"], spike_info)

if stats.get("promotional_count", 0) > 0:
    st.caption(f"ℹ️ {stats['promotional_count']} promotional/ad mention(s) excluded from sentiment % "
               f"(shown separately below).")

# --- Row 0: Brand Health Score ---
st.subheader("Brand Health Score")
hcol1, hcol2 = st.columns([1, 3])
with hcol1:
    band_color = {"Strong": "green", "Healthy": "blue", "At Risk": "orange", "Critical": "red"}.get(health["band"], "gray")
    st.markdown(f"<div style='font-size:48px;font-weight:bold;color:{band_color};'>{health['overall']}</div>"
                f"<div style='font-size:18px;color:{band_color};'>{health['band']}</div>", unsafe_allow_html=True)
with hcol2:
    comp_df = pd.DataFrame([
        {"component": "Sentiment (40%)", "score": health["components"]["sentiment"]},
        {"component": "Share of Voice (25%)", "score": health["components"]["share_of_voice"]},
        {"component": "Momentum (20%)", "score": health["components"]["momentum"]},
        {"component": "Crisis Risk (15%)", "score": health["components"]["crisis_risk"]},
    ])
    fig_health = px.bar(comp_df, x="component", y="score", range_y=[0, 100], color="component")
    st.plotly_chart(fig_health, use_container_width=True)
st.caption(f"Calculation: {health['calculation_trace']}")

# --- Row 1: Share of Voice + Anomaly status ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Share of Voice")
    sov_df = pd.DataFrame([
        {"brand": b, "mentions": len(apply_filters(mentions))}
        for b, mentions in brand_data.items()
    ])
    fig_sov = px.pie(sov_df, names="brand", values="mentions", hole=0.4)
    st.plotly_chart(fig_sov, use_container_width=True)

with col2:
    st.subheader("Crisis Status (30-day rolling baseline)")
    if spike_info.get("insufficient_baseline"):
        st.info(f"Not enough baseline history yet ({spike_info['prior_days_of_data']} prior day(s) of data). "
                f"Run the pipeline daily to build up the 30-day baseline.")
    elif spike_info["is_spike"]:
        st.error(f"SPIKE DETECTED for {brand} ({spike_info['method']} method)")
    else:
        st.success(f"Normal — no spike for {brand}")
    st.metric("Today's negative mentions", spike_info["today_count"])
    st.metric("30-day baseline mean", spike_info["baseline_mean"])
    st.metric("Z-score", spike_info.get("z_score"))
    st.metric("EWMA upper control limit", spike_info.get("ewma_ucl"))

# --- Row 2: Competitor Benchmarking ---
st.subheader("Competitor Benchmarking — every KPI")
bench_df = pd.DataFrame(stats.get("benchmark", {})).T
if not bench_df.empty:
    display_df = bench_df.drop(columns=["mention_growth_pct"], errors="ignore").rename(
        columns={"mention_growth_display": "mention_growth"}
    )
    st.dataframe(display_df, use_container_width=True)
    metric_choice = st.selectbox(
        "Compare on metric",
        ["weighted_sentiment_score", "share_of_voice_pct", "positive_pct", "negative_pct",
         "mention_growth_pct", "source_diversity"],
        index=0,
    )
    bench_plot_df = bench_df.reset_index().rename(columns={"index": "brand"})
    if metric_choice == "mention_growth_pct" and bench_plot_df["mention_growth_pct"].isnull().any():
        st.caption("⚠️ Growth is N/A for brand(s) with only one day of data — shown as 0 in this chart, "
                   "not a real 0% growth value. Check the table above for the honest 'N/A' label.")
        bench_plot_df["mention_growth_pct"] = bench_plot_df["mention_growth_pct"].fillna(0)
    fig_bench = px.bar(bench_plot_df, x="brand", y=metric_choice, color="brand")
    st.plotly_chart(fig_bench, use_container_width=True)

# --- Row 3: Sentiment trend over time (drill-down: click filters above to narrow) ---
st.subheader(f"Sentiment Trend — {brand}")
df = pd.DataFrame(primary_filtered)
if not df.empty:
    df["date"] = pd.to_datetime(df["fetched_at"]).dt.date
    trend = df.groupby(["date", "sentiment_label"]).size().reset_index(name="count")
    fig_trend = px.line(trend, x="date", y="count", color="sentiment_label", markers=True,
                         color_discrete_map={"positive": "green", "negative": "red", "neutral": "gray"})
    st.plotly_chart(fig_trend, use_container_width=True)
else:
    st.info("No mentions match the current filters.")

# --- Row 4: Source & sentiment breakdown ---
col3, col4 = st.columns(2)

with col3:
    st.subheader("Mentions by Source")
    if not df.empty:
        source_counts = df["source"].value_counts().reset_index()
        source_counts.columns = ["source", "count"]
        fig_source = px.bar(source_counts, x="source", y="count", color="source")
        st.plotly_chart(fig_source, use_container_width=True)

with col4:
    st.subheader("Sentiment Breakdown")
    if not df.empty:
        sent_counts = df["sentiment_label"].value_counts().reset_index()
        sent_counts.columns = ["sentiment", "count"]
        fig_sent = px.bar(sent_counts, x="sentiment", y="count", color="sentiment",
                           color_discrete_map={"positive": "green", "negative": "red", "neutral": "gray"})
        st.plotly_chart(fig_sent, use_container_width=True)

# --- Row 5: Discussion themes (topic modeling) ---
st.subheader("Discussion Themes (Topic Modeling)")
if st.button("Run topic modeling on current filtered data"):
    with st.spinner("Modeling topics..."):
        topics_result = extract_topics(primary_filtered, brand)
    topics = topics_result.get("topics", {})
    if not topics:
        st.info("Not enough volume in the current filter to model themes reliably. Try widening filters/lookback.")
    else:
        for t_id, t in sorted(topics.items(), key=lambda kv: -kv[1]["count"]):
            with st.expander(f"Theme {t_id} — {', '.join(t['keywords'][:5])} ({t['count']} mentions)"):
                for ex in t["examples"]:
                    st.write(f"[{ex['source']}] {ex['text'][:200]}")
                    st.caption(ex.get("url", ""))

# --- Row 6: Named entities ---
st.subheader("Named Entities (People, Orgs, Products)")
if st.button("Extract named entities on current filtered data"):
    with st.spinner("Running NER..."):
        entities_result = extract_entities(primary_filtered, brand, competitors=competitors)
    if not entities_result.get("available"):
        st.info("spaCy model not installed. Run: `pip install spacy && python -m spacy download en_core_web_sm`")
    else:
        by_type = entities_result.get("by_type", {})
        if not by_type:
            st.info("No named entities detected in the current filter.")
        for label, items in by_type.items():
            st.write(f"**{entities_result['label_display'].get(label, label)}**")
            ent_df = pd.DataFrame(items, columns=["entity", "count"])
            st.dataframe(ent_df, use_container_width=True, height=150)

# --- Row 7: Recent mentions feed (drill-down table) ---
st.subheader("Recent Mentions (drill-down)")
if not df.empty:
    display_cols = ["source", "sentiment_label", "sentiment_score", "text", "url", "fetched_at"]
    if "topic_label" in df.columns:
        display_cols.insert(2, "topic_label")
    display_df = df[[c for c in display_cols if c in df.columns]].sort_values("fetched_at", ascending=False)
    st.dataframe(display_df, use_container_width=True, height=400)
