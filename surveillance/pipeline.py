from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from .alerts import assign_alert_levels
from .data_engineering import (
    ensure_all_districts_present,
    load_and_clean_covid,
    load_population_from_geo,
    merge_weekly_with_population,
    daily_to_weekly,
)
from .detection import detect_outbreaks
from .metrics import add_epidemiological_metrics
from .synthetic_surveillance import build_multidisease_surveillance_dataset


def find_covid_file(base_dir: Path) -> Path:
    candidates = sorted(base_dir.glob("*covid*.csv")) + sorted(base_dir.glob("*COVID*.csv"))
    if not candidates:
        raise FileNotFoundError(
            "No COVID input file found. Provide --covid-file, e.g. district_daily_covid.csv"
        )
    return candidates[0]


def run_pipeline(
    base_dir: Path,
    geo_file: str = "karnataka_districts_with_population.geojson",
    covid_file: Optional[str] = None,
    weekly_output: str = "karnataka_weekly_covid_with_population.csv",
    surveillance_output: str = "karnataka_surveillance_weekly_facility.csv",
    alerts_output: str = "karnataka_outbreak_alerts.csv",
) -> None:
    geo_path = base_dir / geo_file
    covid_path = (base_dir / covid_file) if covid_file else find_covid_file(base_dir)

    print(f"[INFO] Geo file: {geo_path.name}")
    print(f"[INFO] COVID file: {covid_path.name}")

    population = load_population_from_geo(geo_path)
    covid_daily = load_and_clean_covid(covid_path, population["district"])
    weekly = daily_to_weekly(covid_daily, population["district"])
    weekly = merge_weekly_with_population(weekly, population)
    ensure_all_districts_present(weekly, population["district"])
    weekly = weekly.rename(columns={"cases": "covid_cases", "deaths": "covid_deaths"})
    weekly.to_csv(base_dir / weekly_output, index=False)

    weekly_for_synth = weekly.rename(columns={"covid_cases": "cases", "covid_deaths": "deaths"})
    surveillance = build_multidisease_surveillance_dataset(weekly_for_synth, seed=42)
    surveillance = add_epidemiological_metrics(surveillance)
    surveillance.to_csv(base_dir / surveillance_output, index=False)

    detection_df = detect_outbreaks(surveillance)
    alerts_df = assign_alert_levels(detection_df, surveillance)
    alerts_df.to_csv(base_dir / alerts_output, index=False)

    print("[CHECK] Final district count:", surveillance["district"].nunique())
    print("[CHECK] Disease count:", surveillance["disease"].nunique())
    print("[CHECK] Facilities:", sorted(surveillance["facility"].unique()))
    print("[CHECK] Surveillance rows:", len(surveillance))
    print("[CHECK] Alerts triggered:", int((alerts_df["alert_level"] != "Normal").sum()))

    print("\n[SUMMARY] Top alert sample:")
    sample = alerts_df.loc[alerts_df["alert_level"] != "Normal", [
        "week",
        "district",
        "disease",
        "cases",
        "alert_level",
        "alert_moving_avg",
        "alert_ears_c1",
        "alert_cusum",
        "multi_facility_cluster",
    ]].head(20)
    if sample.empty:
        print("No active alerts in current run.")
    else:
        print(sample.to_string(index=False))

    print("\n[SUMMARY] Case statistics by disease:")
    stats = (
        surveillance.groupby("disease")["cases"]
        .agg(["count", "sum", "mean", "max"])
        .reset_index()
    )
    print(stats.to_string(index=False))

