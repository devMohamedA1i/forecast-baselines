"""CLI for ml-forecast-baselines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import forecast


def build_parser():
    p = argparse.ArgumentParser(
        prog="ml-forecast-baselines", description="Forecast a numeric series with baseline methods."
    )
    p.add_argument(
        "series",
        nargs="?",
        default="-",
        type=Path,
        help="JSON list of numbers or JSONL {value} (demo if omitted)",
    )
    p.add_argument(
        "--method",
        default="seasonal_naive",
        choices=["seasonal_naive", "moving_average", "rolling_median", "ses", "holt_winters"],
    )
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--season", type=int, default=4)
    p.add_argument("--json", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if str(args.series) == "-":
            series = [10.0, 12.0, 11.0, 13.0, 12.0, 14.0, 13.0, 15.0]
        else:
            text = args.series.read_text(encoding="utf-8").strip()
            if text.startswith("["):
                series = [float(v) for v in json.loads(text)]
            else:
                series = [
                    float(json.loads(line)["value"]) for line in text.splitlines() if line.strip()
                ]
        predictions = forecast(series, steps=args.steps, method=args.method, season=args.season)
        result = {"method": args.method, "season": args.season, "forecast": predictions}
        print(json.dumps(result, indent=2) if args.json else predictions)
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
