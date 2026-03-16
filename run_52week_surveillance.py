from __future__ import annotations

import argparse
from pathlib import Path

from surveillance.data_engineering import (
    daily_to_weekly,
    load_and_clean_covid,
    load_population_from_geo,
    merge_weekly_with_population,
)
from surveillance.historical_surveillance import (
    generate_52_week_surveillance_dataset,
    save_outputs,
    validate_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 52-week IDSP-style surveillance dataset from latest COVID snapshot."
    )
    parser.add_argument("--base-dir", default=".", help="Input/output working directory.")
    parser.add_argument(
        "--geo-file",
        default="karnataka_districts_with_population.geojson",
        help="GeoJSON with district and total_population columns.",
    )
    parser.add_argument(
        "--covid-file",
        default="district_level_latest.csv",
        help="District-level COVID snapshot file (csv/parquet).",
    )
    parser.add_argument(
        "--facility-output",
        default="karnataka_surveillance_52w_facility.csv",
        help="Output CSV: facility-level final surveillance dataset.",
    )
    parser.add_argument(
        "--district-output",
        default="karnataka_surveillance_52w_district.csv",
        help="Output CSV: district-level generated dataset.",
    )
    parser.add_argument(
        "--alerts-output",
        default="karnataka_surveillance_52w_alerts.csv",
        help="Output CSV: outbreak detection alerts.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)

    geo_path = base_dir / args.geo_file
    covid_path = base_dir / args.covid_file
    if not geo_path.exists():
        raise FileNotFoundError(f"Missing geo file: {geo_path}")
    if not covid_path.exists():
        raise FileNotFoundError(f"Missing covid file: {covid_path}")

    print(f"[INFO] Geo file: {geo_path.name}")
    print(f"[INFO] COVID snapshot file: {covid_path.name}")

    population = load_population_from_geo(geo_path)
    covid_daily = load_and_clean_covid(covid_path, population["district"])
    covid_weekly = daily_to_weekly(covid_daily, population["district"])
    covid_weekly = merge_weekly_with_population(covid_weekly, population)

    facility_df, district_df, alerts_df = generate_52_week_surveillance_dataset(
        covid_snapshot_weekly=covid_weekly,
        population=population,
        seed=args.seed,
    )

    save_outputs(
        base_dir=base_dir,
        facility_df=facility_df,
        district_df=district_df,
        alerts_df=alerts_df,
        facility_output=args.facility_output,
        district_output=args.district_output,
        alerts_output=args.alerts_output,
    )
    validate_outputs(facility_df, alerts_df)

    print(f"\n[SUCCESS] Saved: {base_dir / args.facility_output}")
    print(f"[SUCCESS] Saved: {base_dir / args.district_output}")
    print(f"[SUCCESS] Saved: {base_dir / args.alerts_output}")


if __name__ == "__main__":
    main()

