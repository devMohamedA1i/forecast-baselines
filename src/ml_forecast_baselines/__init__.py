"""Forecasting baselines."""

from .core import (
    forecast,
    holt_winters,
    moving_average_forecast,
    rolling_median_forecast,
    seasonal_naive,
    simple_exponential_smoothing,
)

__version__ = "0.1.0"
__all__ = [
    "forecast",
    "holt_winters",
    "moving_average_forecast",
    "rolling_median_forecast",
    "seasonal_naive",
    "simple_exponential_smoothing",
]
