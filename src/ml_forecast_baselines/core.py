"""Forecasting baselines: seasonal naive, rolling stats, SES, Holt-Winters."""

from __future__ import annotations

import statistics


def seasonal_naive(series, steps, season=1):
    values = [float(v) for v in series or []]
    if len(values) < season:
        raise ValueError("series shorter than season")
    base = values[-season:]
    return [base[i % season] for i in range(int(steps))]


def moving_average_forecast(series, steps, window=3):
    values = [float(v) for v in series or []]
    if not values:
        raise ValueError("series must be non-empty")
    window = max(1, min(int(window), len(values)))
    return [round(statistics.fmean(values[-window:]), 6) for _ in range(int(steps))]


def rolling_median_forecast(series, steps, window=5):
    values = [float(v) for v in series or []]
    if not values:
        raise ValueError("series must be non-empty")
    window = max(1, min(int(window), len(values)))
    return [round(statistics.median(values[-window:]), 6) for _ in range(int(steps))]


def simple_exponential_smoothing(series, steps, alpha=0.3):
    values = [float(v) for v in series or []]
    if not values:
        raise ValueError("series must be non-empty")
    level = values[0]
    for value in values[1:]:
        level = alpha * value + (1 - alpha) * level
    return [round(level, 6) for _ in range(int(steps))]


def holt_winters(series, steps, season=4, alpha=0.3, beta=0.1, gamma=0.2):
    """Additive Holt-Winters with seasonal indices from the first seasons."""
    values = [float(v) for v in series or []]
    if len(values) < 2 * season:
        raise ValueError("series needs at least two full seasons")
    n_seasons = len(values) // season
    seasonal = []
    for j in range(season):
        seasonal.append(statistics.fmean(values[s * season + j] for s in range(n_seasons)))
    grand = statistics.fmean(seasonal)
    seasonal = [s - grand for s in seasonal]
    level = statistics.fmean(values[:season])
    trend = (statistics.fmean(values[season : 2 * season]) - level) / season
    seasonals = list(seasonal)
    for t, value in enumerate(values):
        idx = t % season
        if t < season:
            continue
        prev_level, prev_trend = level, trend
        level = alpha * (value - seasonals[idx]) + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * prev_trend
        seasonals[idx] = gamma * (value - level) + (1 - gamma) * seasonals[idx]
    out = []
    n = len(values)
    for h in range(1, int(steps) + 1):
        idx = (n + h - 1) % season
        out.append(round(level + h * trend + seasonals[idx], 6))
    return out


def forecast(series, steps=5, method="seasonal_naive", season=4, **kwargs):
    if method == "seasonal_naive":
        return seasonal_naive(series, steps, season=season)
    if method == "moving_average":
        return moving_average_forecast(series, steps, window=kwargs.get("window", 3))
    if method == "rolling_median":
        return rolling_median_forecast(series, steps, window=kwargs.get("window", 5))
    if method == "ses":
        return simple_exponential_smoothing(series, steps, alpha=kwargs.get("alpha", 0.3))
    if method == "holt_winters":
        return holt_winters(
            series,
            steps,
            season=season,
            alpha=kwargs.get("alpha", 0.3),
            beta=kwargs.get("beta", 0.1),
            gamma=kwargs.get("gamma", 0.2),
        )
    raise ValueError(f"unknown forecast method: {method}")
