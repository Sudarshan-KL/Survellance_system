from __future__ import annotations

import argparse
from pathlib import Path

from surveillance.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Karnataka IDSP-style multi-disease surveillance pipeline."
    )
    parser.add_argument(
        "--base-dir",
        default=".",
        help="Directory containing input files (default: current directory).",
    )
    parser.add_argument(
        "--geo-file",
        default="karnataka_districts_with_population.geojson",
        help="District geojson with population column.",
    )
    parser.add_argument(
        "--covid-file",
        default=None,
        help="Daily district COVID data (.csv/.parquet). If omitted, auto-detect *covid*.csv.",
    )
    parser.add_argument(
        "--weekly-output",
        default="karnataka_weekly_covid_with_population.csv",
        help="Output CSV for weekly COVID+population.",
    )
    parser.add_argument(
        "--surveillance-output",
        default="karnataka_surveillance_weekly_facility.csv",
        help="Output CSV for final multi-disease surveillance dataset.",
    )
    parser.add_argument(
        "--alerts-output",
        default="karnataka_outbreak_alerts.csv",
        help="Output CSV for detection and alert signals.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        base_dir=Path(args.base_dir),
        geo_file=args.geo_file,
        covid_file=args.covid_file,
        weekly_output=args.weekly_output,
        surveillance_output=args.surveillance_output,
        alerts_output=args.alerts_output,
    )


if __name__ == "__main__":
    main()

