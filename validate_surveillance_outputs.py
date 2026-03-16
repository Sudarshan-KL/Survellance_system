from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


FACILITY_FILE = "karnataka_surveillance_52w_facility.csv"
DISTRICT_FILE = "karnataka_surveillance_52w_district.csv"
ALERTS_FILE = "karnataka_surveillance_52w_alerts.csv"
POPULATION_FILE = "karnataka_district_population_2011.csv"

EXPECTED_WEEKS = 52
EXPECTED_DISTRICTS = 30
EXPECTED_DISEASES = 7
EXPECTED_FACILITIES = 4
EXPECTED_ROWS = 43680
EARS_WINDOW = 7
CUSUM_BASELINE_WINDOW = 5


@dataclass
class PhaseResult:
    name: str
    passed: bool
    warnings: List[str]
    failures: List[str]


def normalize_district_name(name: object) -> str:
    if pd.isna(name):
        return ""
    aliases = {
        "bangalore": "bengaluru",
        "bangalore urban": "bengaluru",
        "bangalore rural": "bengaluru rural",
        "bengaluru urban": "bengaluru",
        "bagalkot": "bagalkote",
        "belgaum": "belagavi",
        "bellary": "ballari",
        "gulbarga": "kalaburagi",
        "bijapur": "vijayapura",
        "chikmagalur": "chikkamagaluru",
        "shimoga": "shivamogga",
        "chamarajanagara": "chamarajanagar",
        "mysuru": "mysore",
        "tumakuru": "tumkur",
    }
    value = str(name).strip().lower()
    value = " ".join(value.replace("&", " and ").split())
    value = aliases.get(value, value)
    return value.title()


def print_header(title: str) -> None:
    print(f"\n{'=' * 72}")
    print(title)
    print(f"{'=' * 72}")


def load_inputs(base_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    facility = pd.read_csv(base_dir / FACILITY_FILE, parse_dates=["week"])
    district = pd.read_csv(base_dir / DISTRICT_FILE, parse_dates=["week"])
    alerts = pd.read_csv(base_dir / ALERTS_FILE, parse_dates=["week"])
    facility["district"] = facility["district"].map(normalize_district_name)
    district["district"] = district["district"].map(normalize_district_name)
    alerts["district"] = alerts["district"].map(normalize_district_name)
    return facility, district, alerts


def validate_structure(facility: pd.DataFrame) -> PhaseResult:
    name = "PHASE 1 - STRUCTURAL VALIDATION"
    warnings: List[str] = []
    failures: List[str] = []

    weeks = facility["week"].nunique()
    districts = facility["district"].nunique()
    diseases = facility["disease"].nunique()
    facilities = facility["facility"].nunique()
    rows = len(facility)

    if weeks != EXPECTED_WEEKS:
        failures.append(f"Expected {EXPECTED_WEEKS} weeks, found {weeks}.")
    if districts != EXPECTED_DISTRICTS:
        failures.append(f"Expected {EXPECTED_DISTRICTS} districts, found {districts}.")
    if diseases != EXPECTED_DISEASES:
        failures.append(f"Expected {EXPECTED_DISEASES} diseases, found {diseases}.")
    if facilities != EXPECTED_FACILITIES:
        failures.append(f"Expected {EXPECTED_FACILITIES} facilities, found {facilities}.")
    if rows != EXPECTED_ROWS:
        failures.append(f"Expected {EXPECTED_ROWS} rows, found {rows}.")

    key_cols = ["week", "district", "facility", "disease", "cases", "deaths"]
    null_counts = facility[key_cols].isna().sum()
    null_bad = null_counts[null_counts > 0]
    if not null_bad.empty:
        failures.append(f"Nulls in key columns: {null_bad.to_dict()}")

    neg_cases = int((facility["cases"] < 0).sum())
    neg_deaths = int((facility["deaths"] < 0).sum())
    if neg_cases > 0 or neg_deaths > 0:
        failures.append(f"Negative values found. cases={neg_cases}, deaths={neg_deaths}")

    invalid_cd = int((facility["cases"] < facility["deaths"]).sum())
    if invalid_cd > 0:
        failures.append(f"Rows with cases < deaths: {invalid_cd}")

    print_header(name)
    print(f"Weeks: {weeks}")
    print(f"Districts: {districts}")
    print(f"Diseases: {diseases}")
    print(f"Facilities: {facilities}")
    print(f"Rows: {rows}")
    if failures:
        print("FAILURES:")
        for msg in failures:
            print(f"- {msg}")
    else:
        print("PASS")
    return PhaseResult(name=name, passed=len(failures) == 0, warnings=warnings, failures=failures)


def validate_aggregation(facility: pd.DataFrame, district: pd.DataFrame) -> PhaseResult:
    name = "PHASE 2 - AGGREGATION VALIDATION"
    warnings: List[str] = []
    failures: List[str] = []

    recomputed = (
        facility.groupby(["week", "district", "disease"], as_index=False)[["cases", "deaths"]]
        .sum()
        .rename(columns={"cases": "cases_re", "deaths": "deaths_re"})
    )
    target = district.rename(columns={"cases": "cases_ref", "deaths": "deaths_ref"})
    merged = recomputed.merge(target, on=["week", "district", "disease"], how="outer", indicator=True)

    missing_left = merged[merged["_merge"] == "right_only"]
    missing_right = merged[merged["_merge"] == "left_only"]
    if not missing_left.empty:
        failures.append(f"Rows present in district file but missing in recomputed: {len(missing_left)}")
    if not missing_right.empty:
        failures.append(f"Rows present in recomputed but missing in district file: {len(missing_right)}")

    both = merged[merged["_merge"] == "both"].copy()
    both["case_match"] = both["cases_re"] == both["cases_ref"]
    both["death_match"] = both["deaths_re"] == both["deaths_ref"]
    case_mismatch = int((~both["case_match"]).sum())
    death_mismatch = int((~both["death_match"]).sum())

    if case_mismatch > 0:
        failures.append(f"Case mismatches: {case_mismatch}")
    if death_mismatch > 0:
        failures.append(f"Death mismatches: {death_mismatch}")

    print_header(name)
    print(f"Compared rows: {len(merged)}")
    print(f"Case mismatches: {case_mismatch}")
    print(f"Death mismatches: {death_mismatch}")
    if case_mismatch > 0 or death_mismatch > 0:
        print("Mismatch sample:")
        sample = both.loc[(~both["case_match"]) | (~both["death_match"]), [
            "week", "district", "disease", "cases_re", "cases_ref", "deaths_re", "deaths_ref"
        ]].head(10)
        if not sample.empty:
            print(sample.to_string(index=False))
    if failures:
        print("FAILURES:")
        for msg in failures:
            print(f"- {msg}")
    else:
        print("PASS")
    return PhaseResult(name=name, passed=len(failures) == 0, warnings=warnings, failures=failures)


def _weekly_mean_by_disease(district: pd.DataFrame, disease: str) -> pd.Series:
    d = district[district["disease"] == disease].copy()
    d["week_idx"] = d["week"].dt.isocalendar().week.astype(int)
    return d.groupby("week_idx")["cases"].mean()


def _find_consecutive_true(mask: pd.Series, streak_len: int) -> bool:
    run = 0
    for flag in mask.to_numpy():
        if bool(flag):
            run += 1
            if run >= streak_len:
                return True
        else:
            run = 0
    return False


def validate_epi_sanity(district: pd.DataFrame) -> PhaseResult:
    name = "PHASE 3 - EPIDEMIOLOGICAL SANITY CHECKS"
    warnings: List[str] = []
    failures: List[str] = []

    dengue_w = _weekly_mean_by_disease(district, "Dengue")
    malaria_w = _weekly_mean_by_disease(district, "Malaria")
    ari_w = _weekly_mean_by_disease(district, "ARI")
    diarrhea_w = _weekly_mean_by_disease(district, "Diarrhea")

    dengue_peak = int(dengue_w.idxmax())
    malaria_peak = int(malaria_w.idxmax())
    ari_peak = int(ari_w.idxmax())
    diarrhea_peak = int(diarrhea_w.idxmax())

    if not (25 <= dengue_peak <= 35):
        failures.append(f"Dengue peak week not in 25-35. Found: {dengue_peak}")
    if not (25 <= malaria_peak <= 35):
        failures.append(f"Malaria peak week not in 25-35. Found: {malaria_peak}")
    if not (ari_peak >= 48 or ari_peak <= 4):
        failures.append(f"ARI peak week not in winter window (48-4). Found: {ari_peak}")
    if not (12 <= diarrhea_peak <= 20):
        failures.append(f"Diarrhea peak week not in 12-20. Found: {diarrhea_peak}")

    measles = district[district["disease"] == "Measles"].copy().sort_values(["district", "week"])
    measles_cluster_found = False
    for _, grp in measles.groupby("district"):
        baseline = grp["cases"].shift(1).rolling(8, min_periods=3).median().fillna(0.0)
        spike = grp["cases"] >= np.maximum(3.0 * np.maximum(baseline, 1.0), 5.0)
        if _find_consecutive_true(spike, streak_len=3):
            measles_cluster_found = True
            break
    if not measles_cluster_found:
        failures.append("No 3-consecutive-week measles spike cluster detected in any district.")

    dengue_var = float(district[district["disease"] == "Dengue"]["cases"].var(ddof=0))
    tb_var = float(district[district["disease"] == "TB"]["cases"].var(ddof=0))
    if not (tb_var < dengue_var):
        failures.append(f"TB variance should be lower than Dengue variance. TB={tb_var:.4f}, Dengue={dengue_var:.4f}")

    print_header(name)
    print(f"Dengue peak week: {dengue_peak}")
    print(f"Malaria peak week: {malaria_peak}")
    print(f"ARI peak week: {ari_peak}")
    print(f"Diarrhea peak week: {diarrhea_peak}")
    print(f"Measles cluster found: {measles_cluster_found}")
    print(f"TB variance: {tb_var:.4f}")
    print(f"Dengue variance: {dengue_var:.4f}")
    if failures:
        print("FAILURES:")
        for msg in failures:
            print(f"- {msg}")
    else:
        print("PASS")
    return PhaseResult(name=name, passed=len(failures) == 0, warnings=warnings, failures=failures)


def _recompute_detection_columns(sample: pd.DataFrame) -> pd.DataFrame:
    s = sample.sort_values("week").copy()
    s["ma_mean_5_re"] = s["cases"].shift(1).rolling(5, min_periods=2).mean()
    s["ma_std_5_re"] = s["cases"].shift(1).rolling(5, min_periods=2).std().fillna(0.0)
    s["ears_mean_re"] = s["cases"].shift(1).rolling(EARS_WINDOW, min_periods=3).mean()
    s["ears_std_re"] = s["cases"].shift(1).rolling(EARS_WINDOW, min_periods=3).std()
    safe_std = s["ears_std_re"].replace(0, np.nan)
    s["ears_c1_z_re"] = ((s["cases"] - s["ears_mean_re"]) / safe_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    expected = s["cases"].shift(1).rolling(CUSUM_BASELINE_WINDOW, min_periods=3).mean()
    fallback = s["cases"].expanding().mean().shift(1)
    s["cusum_expected_re"] = expected.fillna(fallback).fillna(0.0)
    cusum = []
    prev = 0.0
    for obs, exp in zip(s["cases"].to_numpy(), s["cusum_expected_re"].to_numpy()):
        prev = max(0.0, prev + (float(obs) - float(exp)))
        cusum.append(prev)
    s["cusum_stat_re"] = cusum
    return s


def validate_detection_logic(alerts: pd.DataFrame) -> PhaseResult:
    name = "PHASE 4 - OUTBREAK DETECTION VALIDATION"
    warnings: List[str] = []
    failures: List[str] = []

    required = [
        "district", "disease", "week", "cases",
        "ma_mean_5", "ma_std_5", "ears_mean", "ears_std", "ears_c1_z",
        "cusum_expected", "cusum_stat", "alert_level",
    ]
    missing_cols = [c for c in required if c not in alerts.columns]
    if missing_cols:
        failures.append(f"Alerts file missing required columns: {missing_cols}")
        print_header(name)
        print("FAIL")
        for msg in failures:
            print(f"- {msg}")
        return PhaseResult(name=name, passed=False, warnings=warnings, failures=failures)

    sample_key = (
        alerts.groupby(["district", "disease"], as_index=False)
        .size()
        .sort_values("size", ascending=False)
        .iloc[0][["district", "disease"]]
    )
    district_name = sample_key["district"]
    disease_name = sample_key["disease"]
    sample = alerts[(alerts["district"] == district_name) & (alerts["disease"] == disease_name)].copy()
    sample = _recompute_detection_columns(sample)

    tol = 1e-6
    ma_ok = np.allclose(
        sample["ma_mean_5"].fillna(-9999).to_numpy(),
        sample["ma_mean_5_re"].fillna(-9999).to_numpy(),
        rtol=0.0,
        atol=tol,
    ) and np.allclose(
        sample["ma_std_5"].fillna(-9999).to_numpy(),
        sample["ma_std_5_re"].fillna(-9999).to_numpy(),
        rtol=0.0,
        atol=tol,
    )
    ears_ok = np.allclose(
        sample["ears_c1_z"].fillna(0.0).to_numpy(),
        sample["ears_c1_z_re"].fillna(0.0).to_numpy(),
        rtol=0.0,
        atol=1e-5,
    )
    cusum_non_negative = bool((sample["cusum_stat"] >= -tol).all())
    cusum_recurrence_ok = np.allclose(
        sample["cusum_stat"].to_numpy(),
        sample["cusum_stat_re"].to_numpy(),
        rtol=0.0,
        atol=1e-5,
    )

    if not ma_ok:
        failures.append("Moving Average columns do not match manual recomputation for sample series.")
    if not ears_ok:
        failures.append("EARS C1 z-score does not match manual recomputation for sample series.")
    if not cusum_non_negative:
        failures.append("CUSUM contains negative values.")
    if not cusum_recurrence_ok:
        failures.append("CUSUM recurrence does not match manual recomputation for sample series.")

    level_counts = alerts["alert_level"].value_counts(dropna=False).to_dict()
    by_disease = alerts.groupby("disease")["alert_level"].value_counts().unstack(fill_value=0)
    red_count = int((alerts["alert_level"] == "Red").sum())
    red_share = red_count / max(len(alerts), 1)
    if red_share > 0.50:
        warnings.append(f"More than 50% rows are Red ({red_share:.2%}).")
    if red_count == 0:
        warnings.append("Zero Red alerts detected (potentially overly conservative).")

    print_header(name)
    print(f"Sample validation series: district={district_name}, disease={disease_name}")
    print(f"Moving Average manual check: {ma_ok}")
    print(f"EARS z-score manual check: {ears_ok}")
    print(f"CUSUM non-negative check: {cusum_non_negative}")
    print(f"CUSUM recurrence check: {cusum_recurrence_ok}")
    print("\nAlert distribution by level:")
    for k in ["Normal", "Yellow", "Orange", "Red"]:
        print(f"- {k}: {int(level_counts.get(k, 0))}")
    print("\nAlert distribution by disease:")
    print(by_disease.to_string())
    if warnings:
        print("\nWARNINGS:")
        for msg in warnings:
            print(f"- {msg}")
    if failures:
        print("\nFAILURES:")
        for msg in failures:
            print(f"- {msg}")
    else:
        print("\nPASS")
    return PhaseResult(name=name, passed=len(failures) == 0, warnings=warnings, failures=failures)


def load_population(base_dir: Path) -> pd.DataFrame:
    pop = pd.read_csv(base_dir / POPULATION_FILE)
    required = {"district", "total_population"}
    if not required.issubset(pop.columns):
        raise ValueError(f"Population file missing required columns {required}.")
    pop = pop[list(required)].copy()
    pop["district"] = pop["district"].map(normalize_district_name)
    pop["total_population"] = pd.to_numeric(pop["total_population"], errors="coerce")
    pop = pop.dropna(subset=["district", "total_population"]).drop_duplicates("district")
    return pop


def validate_metrics(district: pd.DataFrame, population: pd.DataFrame) -> PhaseResult:
    name = "PHASE 5 - METRICS VALIDATION"
    warnings: List[str] = []
    failures: List[str] = []

    at_risk_frac = {
        "COVID-19": 1.00,
        "Dengue": 0.75,
        "Malaria": 0.70,
        "Diarrhea": 0.85,
        "ARI": 0.80,
        "TB": 0.35,
        "Measles": 0.25,
    }
    merged = district.merge(population, on="district", how="left", validate="many_to_one")
    if merged["total_population"].isna().any():
        missing = sorted(merged.loc[merged["total_population"].isna(), "district"].unique().tolist())
        failures.append(f"Population missing for districts: {missing}")
        print_header(name)
        print("FAIL")
        for msg in failures:
            print(f"- {msg}")
        return PhaseResult(name=name, passed=False, warnings=warnings, failures=failures)

    merged["incidence_rate"] = np.where(
        merged["total_population"] > 0,
        (merged["cases"] / merged["total_population"]) * 100000.0,
        0.0,
    )
    merged["population_at_risk"] = merged["disease"].map(at_risk_frac).fillna(0.8) * merged["total_population"]
    merged["attack_rate"] = np.where(
        merged["population_at_risk"] > 0,
        (merged["cases"] / merged["population_at_risk"]) * 100.0,
        0.0,
    )
    merged["cfr"] = np.where(merged["cases"] > 0, (merged["deaths"] / merged["cases"]) * 100.0, 0.0)

    if (merged["incidence_rate"] < 0).any() or (merged["attack_rate"] < 0).any() or (merged["cfr"] < 0).any():
        failures.append("Negative metric values found.")

    disease_cfr = merged.groupby("disease", as_index=False).agg(total_cases=("cases", "sum"), total_deaths=("deaths", "sum"))
    disease_cfr["cfr_pct"] = np.where(
        disease_cfr["total_cases"] > 0,
        (disease_cfr["total_deaths"] / disease_cfr["total_cases"]) * 100.0,
        0.0,
    )
    high_cfr = disease_cfr[disease_cfr["cfr_pct"] > 20.0]
    if not high_cfr.empty:
        failures.append(f"Disease-level CFR > 20%: {high_cfr[['disease', 'cfr_pct']].to_dict(orient='records')}")

    incidence_p99 = float(merged["incidence_rate"].quantile(0.99))
    if incidence_p99 > 2000.0:
        warnings.append(f"Incidence rate p99 is high ({incidence_p99:.2f} per 100k).")

    print_header(name)
    print("Disease-level CFR (%):")
    print(disease_cfr[["disease", "cfr_pct"]].to_string(index=False))
    print(f"Incidence rate p99: {incidence_p99:.2f}")
    if warnings:
        print("WARNINGS:")
        for msg in warnings:
            print(f"- {msg}")
    if failures:
        print("FAILURES:")
        for msg in failures:
            print(f"- {msg}")
    else:
        print("PASS")
    return PhaseResult(name=name, passed=len(failures) == 0, warnings=warnings, failures=failures)


def print_final_summary(results: List[PhaseResult]) -> None:
    print_header("PHASE 6 - FINAL DIAGNOSTIC SUMMARY")
    overall_pass = all(r.passed for r in results)
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"{r.name}: {status}")
        if r.warnings:
            for msg in r.warnings:
                print(f"  WARNING: {msg}")
        if r.failures:
            for msg in r.failures:
                print(f"  FAILURE: {msg}")
    print(f"\nOVERALL VALIDATION STATUS: {'PASS' if overall_pass else 'FAIL'}")


def main() -> None:
    base_dir = Path(".")
    facility, district, alerts = load_inputs(base_dir)
    population = load_population(base_dir)

    results = [
        validate_structure(facility),
        validate_aggregation(facility, district),
        validate_epi_sanity(district),
        validate_detection_logic(alerts),
        validate_metrics(district, population),
    ]
    print_final_summary(results)


if __name__ == "__main__":
    main()

