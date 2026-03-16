from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .alerts import assign_alert_levels
from .detection import detect_outbreaks


FACILITIES = ["PHC1", "PHC2", "CHC", "District Hospital"]
DISEASES = ["COVID-19", "Dengue", "Malaria", "Diarrhea", "ARI", "TB", "Measles"]


@dataclass(frozen=True)
class DiseaseConfig:
    base_rate_per_100k: float
    cfr: float
    variability: float


DISEASE_CONFIG: Dict[str, DiseaseConfig] = {
    "Dengue": DiseaseConfig(base_rate_per_100k=2.2, cfr=0.0015, variability=0.18),
    "Malaria": DiseaseConfig(base_rate_per_100k=1.8, cfr=0.0012, variability=0.20),
    "Diarrhea": DiseaseConfig(base_rate_per_100k=4.8, cfr=0.0010, variability=0.15),
    "ARI": DiseaseConfig(base_rate_per_100k=6.2, cfr=0.0009, variability=0.14),
    "TB": DiseaseConfig(base_rate_per_100k=1.6, cfr=0.0200, variability=0.06),
    "Measles": DiseaseConfig(base_rate_per_100k=0.08, cfr=0.0040, variability=0.28),
}


CASE_WEIGHTS_BY_DISEASE: Dict[str, np.ndarray] = {
    "COVID-19": np.array([0.29, 0.27, 0.24, 0.20]),
    "Dengue": np.array([0.34, 0.31, 0.22, 0.13]),
    "Malaria": np.array([0.35, 0.31, 0.22, 0.12]),
    "Diarrhea": np.array([0.33, 0.30, 0.24, 0.13]),
    "ARI": np.array([0.30, 0.28, 0.24, 0.18]),
    "TB": np.array([0.23, 0.23, 0.26, 0.28]),
    "Measles": np.array([0.34, 0.30, 0.23, 0.13]),
}
DEATH_WEIGHTS = np.array([0.05, 0.08, 0.17, 0.70])


def _triangular_multiplier(week_num: int, start: int, end: int, peak_boost: float) -> float:
    if week_num < start or week_num > end:
        return 1.0
    mid = (start + end) / 2.0
    half = max((end - start) / 2.0, 1.0)
    shape = max(0.0, 1.0 - abs(week_num - mid) / half)
    return 1.0 + (peak_boost * shape)


def _seasonality_multiplier(disease: str, iso_week: int) -> float:
    # Smooth seasonal windows on ISO weeks to align with validator expectations.
    if disease == "Dengue":
        return _triangular_multiplier(iso_week, 25, 35, peak_boost=2.8)
    if disease == "Malaria":
        return _triangular_multiplier(iso_week, 25, 35, peak_boost=2.4)
    if disease == "Diarrhea":
        return _triangular_multiplier(iso_week, 12, 20, peak_boost=2.2)
    if disease == "ARI":
        if 48 <= iso_week <= 52:
            return _triangular_multiplier(iso_week, 48, 52, peak_boost=2.6)
        if 1 <= iso_week <= 4:
            return _triangular_multiplier(iso_week, 1, 4, peak_boost=1.9)
        return 0.80
    if disease == "TB":
        return 1.0 + 0.05 * np.sin((2.0 * np.pi * iso_week) / 52.0)
    if disease == "Measles":
        return 0.85 + 0.08 * np.sin((2.0 * np.pi * (iso_week + 4)) / 52.0)
    return 1.0


def build_week_calendar(snapshot_week: pd.Timestamp) -> pd.DataFrame:
    weeks = pd.date_range(end=pd.Timestamp(snapshot_week), periods=52, freq="W-MON")
    calendar = pd.DataFrame({"week": weeks, "week_idx": np.arange(1, 53, dtype=int)})
    calendar["iso_week"] = calendar["week"].dt.isocalendar().week.astype(int)
    return calendar


def generate_covid_52_weeks(
    covid_snapshot_weekly: pd.DataFrame,
    week_calendar: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate 51 historical COVID weeks and use real snapshot as week 52."""
    snap = covid_snapshot_weekly.copy()
    snap = snap[["district", "cases", "deaths", "total_population"]].drop_duplicates("district")
    latest_week = week_calendar["week"].max()

    records: List[dict] = []
    for row in snap.itertuples(index=False):
        district = row.district
        pop = float(row.total_population)
        snapshot_cases = int(max(row.cases, 0))
        snapshot_deaths = int(max(row.deaths, 0))

        base_mean = max(snapshot_cases * rng.uniform(0.38, 0.62), 4.0)
        district_factor = rng.uniform(0.85, 1.20)
        observed_cfr = (snapshot_deaths / snapshot_cases) if snapshot_cases > 0 else 0.01
        covid_cfr = float(np.clip(0.7 * observed_cfr + 0.3 * 0.012, 0.004, 0.025))

        for wk_row in week_calendar.itertuples(index=False):
            wk = pd.Timestamp(wk_row.week)
            week_idx = int(wk_row.week_idx)

            if wk == latest_week:
                cases = snapshot_cases
                deaths = snapshot_deaths
            else:
                iso_week = int(wk_row.iso_week)
                seasonal = 1.0 + 0.20 * np.sin((2.0 * np.pi * iso_week) / 52.0)
                wave = _triangular_multiplier(week_idx, 15, 22, peak_boost=1.6)
                lam = base_mean * district_factor * seasonal * wave * rng.uniform(0.90, 1.12)
                cases = int(rng.poisson(max(lam, 0.1)))
                deaths = int(rng.binomial(cases, covid_cfr)) if cases > 0 else 0

            records.append(
                {
                    "week": wk,
                    "district": district,
                    "disease": "COVID-19",
                    "cases": max(cases, 0),
                    "deaths": max(deaths, 0),
                    "total_population": pop,
                    "week_idx": week_idx,
                    "iso_week": int(wk_row.iso_week),
                }
            )

    return pd.DataFrame(records)


def generate_non_covid_52_weeks(
    population: pd.DataFrame,
    week_calendar: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    records: List[dict] = []
    for pop_row in population.itertuples(index=False):
        district = pop_row.district
        pop = float(pop_row.total_population)

        for disease, cfg in DISEASE_CONFIG.items():
            district_factor = rng.lognormal(mean=0.0, sigma=cfg.variability)
            for wk_row in week_calendar.itertuples(index=False):
                week_idx = int(wk_row.week_idx)
                iso_week = int(wk_row.iso_week)
                seasonal = _seasonality_multiplier(disease, iso_week)
                lam = (cfg.base_rate_per_100k / 100000.0) * pop * seasonal * district_factor
                lam *= rng.uniform(0.90, 1.12)
                cases = int(rng.poisson(max(lam, 0.01)))
                deaths = int(rng.binomial(cases, cfg.cfr)) if cases > 0 else 0

                records.append(
                    {
                        "week": pd.Timestamp(wk_row.week),
                        "district": district,
                        "disease": disease,
                        "cases": max(cases, 0),
                        "deaths": max(deaths, 0),
                        "total_population": pop,
                        "week_idx": week_idx,
                        "iso_week": iso_week,
                    }
                )
    return pd.DataFrame(records)


def inject_outbreaks(df: pd.DataFrame, population: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Inject controlled outbreaks: measles cluster and two additional spikes."""
    out = df.copy()
    pop_sorted = population.sort_values("total_population", ascending=False)["district"].tolist()
    if not pop_sorted:
        return out

    measles_district = pop_sorted[2] if len(pop_sorted) > 2 else pop_sorted[0]
    dengue_district = pop_sorted[0]
    diarrhea_district = pop_sorted[1] if len(pop_sorted) > 1 else pop_sorted[0]

    def _apply_spike(disease: str, district: str, iso_weeks: List[int], multipliers: List[float]) -> None:
        for wk, mult in zip(iso_weeks, multipliers):
            mask = (
                (out["disease"] == disease)
                & (out["district"] == district)
                & (out["iso_week"] == wk)
            )
            if not mask.any():
                continue
            current = out.loc[mask, "cases"].to_numpy()
            boosted = np.maximum(np.ceil(current * mult), current + rng.integers(6, 15, size=current.shape[0]))
            out.loc[mask, "cases"] = boosted.astype(int)

            cfr = DISEASE_CONFIG[disease].cfr if disease in DISEASE_CONFIG else 0.01
            out.loc[mask, "deaths"] = np.where(
                out.loc[mask, "cases"] > 0,
                rng.binomial(out.loc[mask, "cases"].astype(int), min(cfr * 1.8, 0.08)),
                0,
            )

    # Measles rare outbreak cluster: 3 consecutive weeks in one district.
    _apply_spike("Measles", measles_district, [33, 34, 35], [8.0, 11.0, 7.0])
    # Controlled spikes to stress-test detectors.
    _apply_spike("Dengue", dengue_district, [30, 31], [2.8, 2.2])
    _apply_spike("Diarrhea", diarrhea_district, [16, 17], [2.2, 1.9])

    return out


def distribute_to_facilities(district_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Split district-level weekly disease burden to facilities with exact summation."""
    def _allocate_deaths_with_cap(case_parts: np.ndarray, deaths_total: int) -> np.ndarray:
        death_parts = np.zeros_like(case_parts, dtype=int)
        remaining = int(max(deaths_total, 0))
        if remaining <= 0:
            return death_parts

        capacity = case_parts.astype(int).copy()
        while remaining > 0 and capacity.sum() > 0:
            valid_idx = np.where(capacity > 0)[0]
            weights = DEATH_WEIGHTS[valid_idx].astype(float)
            if weights.sum() == 0:
                weights = np.ones(len(valid_idx), dtype=float)
            probs = weights / weights.sum()
            chosen = int(rng.choice(valid_idx, p=probs))
            death_parts[chosen] += 1
            capacity[chosen] -= 1
            remaining -= 1
        return death_parts

    rows: List[dict] = []
    for row in district_df.itertuples(index=False):
        disease = row.disease
        cases = int(max(row.cases, 0))
        deaths = int(max(row.deaths, 0))
        case_weights = CASE_WEIGHTS_BY_DISEASE[disease]

        case_parts = rng.multinomial(cases, case_weights) if cases > 0 else np.zeros(4, dtype=int)
        death_parts = _allocate_deaths_with_cap(case_parts, deaths)

        for idx, facility in enumerate(FACILITIES):
            rows.append(
                {
                    "week": row.week,
                    "district": row.district,
                    "facility": facility,
                    "disease": disease,
                    "cases": int(case_parts[idx]),
                    "deaths": int(death_parts[idx]),
                    "total_population": float(row.total_population),
                }
            )
    return pd.DataFrame(rows)


def generate_52_week_surveillance_dataset(
    covid_snapshot_weekly: pd.DataFrame,
    population: pd.DataFrame,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return facility-level final dataset, district-level aggregate, and alerts."""
    rng = np.random.default_rng(seed)

    snapshot_week = pd.Timestamp(covid_snapshot_weekly["week"].max())
    week_calendar = build_week_calendar(snapshot_week)

    covid_district = generate_covid_52_weeks(covid_snapshot_weekly, week_calendar, rng)
    other_district = generate_non_covid_52_weeks(population, week_calendar, rng)
    district_level = pd.concat([covid_district, other_district], ignore_index=True)
    district_level = inject_outbreaks(district_level, population, rng)
    district_level["cases"] = district_level["cases"].clip(lower=0).astype(int)
    district_level["deaths"] = district_level["deaths"].clip(lower=0).astype(int)

    facility_level = distribute_to_facilities(
        district_level[["week", "district", "disease", "cases", "deaths", "total_population"]],
        rng,
    )
    facility_level = facility_level.sort_values(["week", "district", "facility", "disease"]).reset_index(drop=True)

    detection_df = detect_outbreaks(facility_level)
    alerts_df = assign_alert_levels(detection_df, facility_level)
    return facility_level, district_level, alerts_df


def validate_outputs(
    facility_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    expected_districts: int = 30,
    expected_diseases: int = 7,
    expected_weeks: int = 52,
) -> None:
    print("[CHECK] Unique weeks:", facility_df["week"].nunique())
    print("[CHECK] Unique districts:", facility_df["district"].nunique())
    print("[CHECK] Unique diseases:", facility_df["disease"].nunique())
    print("[CHECK] Unique facilities:", facility_df["facility"].nunique())
    print("[CHECK] Total rows:", len(facility_df))
    print("[CHECK] Expected rows:", expected_districts * 4 * expected_diseases * expected_weeks)

    negatives = int(((facility_df["cases"] < 0) | (facility_df["deaths"] < 0)).sum())
    print("[CHECK] Negative values row count:", negatives)

    by_disease = (
        facility_df.groupby("disease", as_index=False)
        .agg(
            rows=("cases", "size"),
            total_cases=("cases", "sum"),
            total_deaths=("deaths", "sum"),
            mean_cases=("cases", "mean"),
            max_cases=("cases", "max"),
        )
    )
    by_disease["cfr_pct"] = np.where(
        by_disease["total_cases"] > 0,
        (by_disease["total_deaths"] / by_disease["total_cases"]) * 100.0,
        0.0,
    )
    print("\n[SUMMARY] Per-disease statistics")
    print(by_disease.to_string(index=False))

    by_district = (
        facility_df.groupby("district", as_index=False)["cases"]
        .sum()
        .rename(columns={"cases": "total_cases"})
        .sort_values("total_cases", ascending=False)
    )
    print("\n[SUMMARY] Case distribution per district (top 10)")
    print(by_district.head(10).to_string(index=False))

    print("\n[SUMMARY] Alert distribution")
    print(alerts_df["alert_level"].value_counts(dropna=False).to_string())


def save_outputs(
    base_dir: Path,
    facility_df: pd.DataFrame,
    district_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    facility_output: str = "karnataka_surveillance_52w_facility.csv",
    district_output: str = "karnataka_surveillance_52w_district.csv",
    alerts_output: str = "karnataka_surveillance_52w_alerts.csv",
) -> None:
    # Strict requested schema for final operational dataset.
    final_cols = ["week", "district", "facility", "disease", "cases", "deaths"]
    facility_df[final_cols].to_csv(base_dir / facility_output, index=False)

    district_df_out = district_df[["week", "district", "disease", "cases", "deaths"]].copy()
    district_df_out.to_csv(base_dir / district_output, index=False)
    alerts_df.to_csv(base_dir / alerts_output, index=False)
