# ml-forecast-baselines

Seasonal naive, rolling median/mean, simple exponential smoothing, and additive Holt-Winters forecast baselines. A Python package for classical ML, feature engineering, and model evaluation that runs locally, with a test suite designed to pass completely offline.

## Problem

Every forecast should beat a naive baseline before it earns complexity. This kit provides those baselines with correct seasonal indexing and trend handling.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Forecast the demo series:

```bash
ml-forecast-baselines --method holt_winters --steps 4 --json
```

3. Seasonal naive on a file:

```bash
ml-forecast-baselines series.json --method seasonal_naive --season 4
```

## Architecture

Seasonal naive repeats the last season. Holt-Winters initializes level/trend/seasonals from the first two seasons, then updates additively per observation; forecasts extend `level + h·trend + seasonal[idx]`.

## Usage

```python
from ml_forecast_baselines import forecast

print(forecast(series, steps=4, method="holt_winters", season=4))
```

CLI flags: positional `series` (or `-` for the demo series), `--method`, `--steps`, `--season`, and `--json`.

## License

Apache-2.0. See [LICENSE](LICENSE).
