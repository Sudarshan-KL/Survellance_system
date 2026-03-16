from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


FACILITIES = ["PHC1", "PHC2", "CHC", "District Hospital"]


@dataclass(frozen=True)
class DiseaseProfile:
    name: str
    base_weekly_rate_per_100k: float
    death_prob: float


DISEASE_PROFILES: List[DiseaseProfile] = [
    DiseaseProfile("Dengue", 1.8, 0.002),
    DiseaseProfile("Malaria", 1.6, 0.0015),
    DiseaseProfile("Diarrhea", 4.0, 0.001),
    DiseaseProfile("ARI", 5.5, 0.0008),
    DiseaseProfile("TB", 1.4, 0.02),
    DiseaseProfile("Measles", 0.20, 0.005),
]


def _seasonality_multiplier(disease: str, week: pd.Timestamp) -> float:
    wk = int(week.isocalendar().week)
    is_monsoon = 23 <= wk <= 40
    is_summer = 14 <= wk <= 22
    is_winter = wk >= 48 or wk <= 8

    if disease in {"Dengue", "Malaria"}:
        return 2.2 if is_monsoon else 0.8
    if disease == "Diarrhea":
        return 2.0 if is_summer else 0.9
    if disease == "ARI":
        return 1.9 if is_winter else 1.0
    if disease == "TB":
        return 1.0
    if disease == "Measles":
        return 0.35
    return 1.0


def _simulate_disease_cases(
    weeks: np.ndarray,
    districts: np.ndarray,
    population_map: Dict[str, float],
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows = []
    for wk in weeks:
        for district in districts:
            pop = float(population_map[district])
            for profile in DISEASE_PROFILES:
                seasonal = _seasonality_multiplier(profile.name, pd.Timestamp(wk))
                lam = (profile.base_weekly_rate_per_100k / 100000.0) * pop * seasonal
                lam *= rng.uniform(0.8, 1.2)
                cases = int(rng.poisson(max(lam, 0.01)))
                deaths = int(rng.binomial(cases, profile.death_prob)) if cases > 0 else 0
                rows.append(
                    {
                        "week": pd.Timestamp(wk),
                        "district": district,
                        "disease": profile.name,
                        "cases": cases,
                        "deaths": deaths,
                        "total_population": pop,
                    }
                )
    return pd.DataFrame(rows)


def _inject_outbreaks(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Inject 3 deterministic outbreaks for validation of detectors."""
    out = df.copy()
    districts = sorted(out["district"].unique())
    if len(districts) < 3:
        return out

    week_sorted = np.sort(out["week"].unique())
    if len(week_sorted) < 12:
        return out

    outbreak_plan = [
        {"disease": "Dengue", "district": districts[0], "start_idx": len(week_sorted) // 3, "duration": 2, "factor": 4.0},
        {"disease": "Diarrhea", "district": districts[1], "start_idx": len(week_sorted) // 2, "duration": 3, "factor": 3.5},
        {"disease": "Measles", "district": districts[2], "start_idx": (2 * len(week_sorted)) // 3, "duration": 2, "factor": 9.0},
    ]

    for plan in outbreak_plan:
        for offset in range(plan["duration"]):
            idx = min(plan["start_idx"] + offset, len(week_sorted) - 1)
            outbreak_week = pd.Timestamp(week_sorted[idx])
            mask = (
                (out["week"] == outbreak_week)
                & (out["district"] == plan["district"])
                & (out["disease"] == plan["disease"])
            )
            boost = np.ceil(out.loc[mask, "cases"] * plan["factor"]).astype(int)
            if boost.empty or int(boost.iloc[0]) == 0:
                boost = pd.Series([rng.integers(8, 20)], index=out.loc[mask].index)
            out.loc[mask, "cases"] = boost.values
            out.loc[mask, "deaths"] = np.ceil(out.loc[mask, "deaths"] * (1 + plan["factor"] / 8)).astype(int)

    return out


def split_district_to_facilities(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Distribute district-level weekly counts into facility-level rows."""
    weights = np.array([0.22, 0.22, 0.26, 0.30])  # PHCs, CHC, district hospital
    rows = []
    for _, row in df.iterrows():
        cases = int(max(row["cases"], 0))
        deaths = int(max(row["deaths"], 0))
        case_parts = rng.multinomial(cases, weights) if cases > 0 else np.zeros(len(FACILITIES), dtype=int)
        death_parts = rng.multinomial(deaths, weights) if deaths > 0 else np.zeros(len(FACILITIES), dtype=int)
        for i, facility in enumerate(FACILITIES):
            rows.append(
                {
                    "week": row["week"],
                    "district": row["district"],
                    "facility": facility,
                    "disease": row["disease"],
                    "cases": int(case_parts[i]),
                    "deaths": int(death_parts[i]),
                    "total_population": float(row["total_population"]),
                }
            )
    return pd.DataFrame(rows)


def build_multidisease_surveillance_dataset(
    weekly_covid: pd.DataFrame, seed: int = 42
) -> pd.DataFrame:
    """Build weekly facility-level surveillance dataset including COVID + synthetic diseases."""
    rng = np.random.default_rng(seed)

    weekly_covid_district = weekly_covid.copy()
    weekly_covid_district["disease"] = "COVID-19"
    weekly_covid_district = weekly_covid_district.rename(columns={"cases": "cases", "deaths": "deaths"})

    weeks = np.sort(weekly_covid_district["week"].unique())
    districts = np.sort(weekly_covid_district["district"].unique())
    population_map = (
        weekly_covid_district[["district", "total_population"]]
        .drop_duplicates("district")
        .set_index("district")["total_population"]
        .to_dict()
    )

    synthetic = _simulate_disease_cases(weeks, districts, population_map, rng)
    synthetic = _inject_outbreaks(synthetic, rng)

    covid_facility = split_district_to_facilities(
        weekly_covid_district[["week", "district", "disease", "cases", "deaths", "total_population"]],
        rng,
    )
    synthetic_facility = split_district_to_facilities(synthetic, rng)

    final_df = pd.concat([covid_facility, synthetic_facility], ignore_index=True)
    final_df = final_df.sort_values(["week", "district", "facility", "disease"]).reset_index(drop=True)
    return final_df

