"""
Anomaly detection — flags a "crisis" when today's negative-mention count is a
genuine statistical outlier vs a 30-day rolling baseline (config.BASELINE_WINDOW_DAYS).

Two proper detection methods, both explainable (no black-box model):

  1. Rolling Z-score:  z = (today - baseline_mean) / baseline_std
     Flags a spike when |z| exceeds SPIKE_STD_MULTIPLIER. Standard, well understood,
     good for catching a single unusually bad day against a stable baseline.

  2. EWMA control chart: an exponentially-weighted moving average gives more weight
     to recent days (alpha = config.EWMA_ALPHA) than a flat 30-day mean does, so it
     reacts faster to a *sustained* upward drift (e.g. sentiment quietly worsening
     over 4-5 days) that a flat-window z-score would smooth over and miss. Control
     limits are EWMA_mean +/- EWMA_L * EWMA_std (classic Lucas & Saccucci formulation).

config.ANOMALY_METHOD picks "zscore", "ewma", or "combined" (fires if either does —
most sensitive, catches both single-day shocks and slow-building drift).

(Prophet is an easy drop-in swap for a longer daily series with weekly seasonality —
see the commented `_prophet_forecast` stub below — but it pulls in cmdstanpy/pystan as
a heavy dependency, so it's left optional rather than required.)
"""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import math
import statistics
import config


def _daily_negative_counts(mentions: list[dict], today: "datetime.date", window_days: int) -> dict:
    daily_negative = defaultdict(int)
    for m in mentions:
        date_str = m["fetched_at"][:10]
        if m.get("sentiment_label") == "negative":
            daily_negative[date_str] += 1
    return daily_negative


def _zscore_check(today_count: float, baseline_counts: list[float], std_multiplier: float):
    if len(baseline_counts) < 2:
        mean, std = (baseline_counts[0] if baseline_counts else 0.0), 0.0
    else:
        mean = statistics.mean(baseline_counts)
        std = statistics.stdev(baseline_counts)

    if std == 0:
        z = 0.0 if today_count == mean else math.copysign(float("inf"), today_count - mean)
    else:
        z = (today_count - mean) / std

    threshold_count = mean + std_multiplier * std
    is_spike = today_count > threshold_count and today_count > 0
    return {
        "baseline_mean": round(mean, 2),
        "baseline_std": round(std, 2),
        "z_score": round(z, 2) if math.isfinite(z) else None,
        "threshold": round(threshold_count, 2),
        "is_spike": is_spike,
    }


def _ewma_check(baseline_counts: list[float], today_count: float, alpha: float, L: float):
    """Runs an EWMA control chart over baseline_counts (oldest -> newest), then checks
    whether today_count breaches the resulting upper control limit."""
    if not baseline_counts:
        return {"ewma_mean": 0.0, "ewma_std": 0.0, "ucl": 0.0, "is_spike": False}

    series = list(baseline_counts)
    ewma = series[0]
    for x in series[1:]:
        ewma = alpha * x + (1 - alpha) * ewma

    std = statistics.stdev(series) if len(series) > 1 else 0.0
    n = len(series)
    # standard EWMA control-limit variance term (asymptotic form)
    ewma_std = std * math.sqrt(alpha / (2 - alpha)) if std > 0 else 0.0
    ucl = ewma + L * ewma_std
    is_spike = today_count > ucl and today_count > 0

    return {
        "ewma_mean": round(ewma, 2),
        "ewma_std": round(ewma_std, 2),
        "ucl": round(ucl, 2),
        "is_spike": is_spike,
    }


def detect_spike(mentions: list[dict], baseline_days: int = None, std_multiplier: float = None,
                  min_baseline_days: int = None, method: str = None):
    """
    mentions: list of dicts with 'fetched_at' and 'sentiment_label'
    Returns a dict with both methods' diagnostics plus a final `is_spike` verdict
    per config.ANOMALY_METHOD ("zscore" | "ewma" | "combined").
    """
    baseline_days = baseline_days or config.BASELINE_WINDOW_DAYS
    std_multiplier = std_multiplier or config.SPIKE_STD_MULTIPLIER
    min_baseline_days = min_baseline_days if min_baseline_days is not None else config.MIN_BASELINE_DAYS
    method = method or config.ANOMALY_METHOD

    today = datetime.now(timezone.utc).date()
    today_str = today.isoformat()

    daily_negative = _daily_negative_counts(mentions, today, baseline_days)
    prior_dates_with_any_data = {m["fetched_at"][:10] for m in mentions if m["fetched_at"][:10] != today_str}
    today_count = daily_negative.get(today_str, 0)

    # oldest -> newest, matches EWMA's expected chronological order
    baseline_counts = [
        daily_negative.get((today - timedelta(days=i)).isoformat(), 0)
        for i in range(baseline_days, 0, -1)
    ]

    zscore_result = _zscore_check(today_count, baseline_counts, std_multiplier)
    ewma_result = _ewma_check(baseline_counts, today_count, config.EWMA_ALPHA, config.EWMA_L)

    insufficient_baseline = len(prior_dates_with_any_data) < min_baseline_days

    if method == "zscore":
        is_spike = zscore_result["is_spike"]
    elif method == "ewma":
        is_spike = ewma_result["is_spike"]
    else:  # combined
        is_spike = zscore_result["is_spike"] or ewma_result["is_spike"]
    is_spike = is_spike and not insufficient_baseline

    return {
        "is_spike": is_spike,
        "method": method,
        "today_count": today_count,
        "baseline_window_days": baseline_days,
        # top-level keys kept for backward-compat with existing dashboard/report/alert code
        "baseline_mean": zscore_result["baseline_mean"],
        "baseline_std": zscore_result["baseline_std"],
        "threshold": zscore_result["threshold"],
        "z_score": zscore_result["z_score"],
        # EWMA diagnostics, for anyone who wants the fuller picture
        "ewma_mean": ewma_result["ewma_mean"],
        "ewma_std": ewma_result["ewma_std"],
        "ewma_ucl": ewma_result["ucl"],
        "zscore_flagged": zscore_result["is_spike"],
        "ewma_flagged": ewma_result["is_spike"],
        "insufficient_baseline": insufficient_baseline,
        "prior_days_of_data": len(prior_dates_with_any_data),
    }


# --- Optional: Prophet-based forecasting (heavier, disabled by default) ---------------
# Uncomment and `pip install prophet` to use Prophet's daily-seasonality forecast +
# uncertainty interval as a third detection method for long-running deployments
# (needs 2-3+ months of daily data to be worth it over EWMA/z-score).
#
# def _prophet_forecast(daily_negative: dict):
#     import pandas as pd
#     from prophet import Prophet
#     df = pd.DataFrame(
#         [{"ds": d, "y": c} for d, c in sorted(daily_negative.items())]
#     )
#     if len(df) < 14:
#         return None  # Prophet needs a reasonable amount of history
#     model = Prophet(interval_width=0.95, weekly_seasonality=True, daily_seasonality=False)
#     model.fit(df)
#     future = model.make_future_dataframe(periods=1)
#     forecast = model.predict(future)
#     return forecast.iloc[-1][["yhat", "yhat_lower", "yhat_upper"]].to_dict()
