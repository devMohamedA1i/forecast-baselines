import json

from ml_forecast_baselines import forecast, holt_winters, seasonal_naive
from ml_forecast_baselines.cli import main

TREND_SEASONAL = [10, 12, 11, 13, 12, 14, 13, 15, 14, 16, 15, 17]


def test_seasonal_naive_repeats_last_season():
    assert seasonal_naive(TREND_SEASONAL, 4, season=4) == [14.0, 16.0, 15.0, 17.0]


def test_smoothing_methods():
    ses = forecast(TREND_SEASONAL, steps=2, method="ses", alpha=0.5)
    assert len(ses) == 2 and ses[0] > 12
    hw = holt_winters(TREND_SEASONAL, steps=4, season=4)
    assert len(hw) == 4
    assert hw[-1] > hw[0]


def test_cli(tmp_path, capsys):
    series = tmp_path / "s.json"
    series.write_text(json.dumps(TREND_SEASONAL))
    assert main([str(series), "--method", "seasonal_naive", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["forecast"] == [14.0, 16.0, 15.0, 17.0]
