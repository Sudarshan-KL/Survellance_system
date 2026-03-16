from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd


DISTRICT_ALIASES: Dict[str, str] = {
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


def normalize_district_name(name: object) -> str:
    """Normalize district names for robust matching."""
    if pd.isna(name):
        return ""
    value = str(name).strip().lower()
    value = " ".join(value.replace("&", " and ").split())
    value = DISTRICT_ALIASES.get(value, value)
    return value.title()


def _find_column(columns: Iterable[str], keywords: Tuple[str, ...]) -> str | None:
    col_lookup = {c.lower().strip(): c for c in columns}
    for lower, original in col_lookup.items():
        if all(k in lower for k in keywords):
            return original
    return None


def _find_state_column(columns: Iterable[str]) -> str | None:
    lowers = [(c.lower().strip(), c) for c in columns]
    for low, original in lowers:
        if low == "state":
            return original
    for low, original in lowers:
        if low == "stname":
            return original
    for low, original in lowers:
        if "state" in low and "code" not in low:
            return original
    return None


def _find_district_column(columns: Iterable[str]) -> str | None:
    lowers = [(c.lower().strip(), c) for c in columns]
    for low, original in lowers:
        if low == "district":
            return original
    for low, original in lowers:
        if low == "dtname":
            return original
    for low, original in lowers:
        if "district" in low and all(x not in low for x in ("key", "code", "note")):
            return original
    for low, original in lowers:
        if "district" in low:
            return original
    return None


def infer_covid_columns(df: pd.DataFrame) -> Dict[str, str]:
    """Infer key columns from varied district-level COVID schemas."""
    cols = list(df.columns)

    state_col = _find_state_column(cols)
    district_col = _find_district_column(cols)
    date_col = _find_column(cols, ("date",)) or _find_column(cols, ("report", "date"))

    cases_col = (
        _find_column(cols, ("delta", "confirmed"))
        or _find_column(cols, ("delta", "case"))
        or _find_column(cols, ("new", "case"))
        or _find_column(cols, ("daily", "case"))
        or _find_column(cols, ("confirmed",))
        or _find_column(cols, ("case",))
    )
    deaths_col = (
        _find_column(cols, ("delta", "deceased"))
        or _find_column(cols, ("delta", "death"))
        or _find_column(cols, ("delta", "fatal"))
        or _find_column(cols, ("new", "death"))
        or _find_column(cols, ("daily", "death"))
        or _find_column(cols, ("deceased",))
        or _find_column(cols, ("death",))
    )

    required = {"district": district_col, "date": date_col, "cases": cases_col}
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise ValueError(f"Could not infer required COVID columns: {missing}. Available: {cols}")

    return {
        "state": state_col,
        "district": district_col,
        "date": date_col,
        "cases": cases_col,
        "deaths": deaths_col,
    }


def load_population_from_geo(geo_path: Path) -> pd.DataFrame:
    gdf = gpd.read_file(geo_path)
    required_cols = {"district", "total_population"}
    if not required_cols.issubset(gdf.columns):
        raise ValueError(
            f"GeoJSON must contain columns {sorted(required_cols)}. "
            f"Found: {list(gdf.columns)}"
        )
    out = gdf[["district", "total_population"]].copy()
    out["district"] = out["district"].map(normalize_district_name)
    out["total_population"] = pd.to_numeric(out["total_population"], errors="coerce")
    out = out.dropna(subset=["district", "total_population"]).drop_duplicates("district")
    return out


def load_and_clean_covid(covid_path: Path, valid_districts: pd.Series) -> pd.DataFrame:
    """Load COVID data, filter Karnataka districts, and normalize schema."""
    suffix = covid_path.suffix.lower()
    if suffix == ".csv":
        raw = pd.read_csv(covid_path)
    elif suffix in {".parquet", ".pq"}:
        raw = pd.read_parquet(covid_path)
    else:
        raise ValueError("COVID file must be .csv or .parquet")

    mapping = infer_covid_columns(raw)

    covid = raw.rename(
        columns={
            mapping["district"]: "district",
            mapping["date"]: "date",
            mapping["cases"]: "cases",
        }
    ).copy()

    if mapping["state"] and mapping["state"] in raw.columns:
        covid["state"] = raw[mapping["state"]].astype(str).str.strip().str.upper()
        covid = covid[covid["state"] == "KARNATAKA"].copy()

    if mapping["deaths"] and mapping["deaths"] in raw.columns:
        covid["deaths"] = raw[mapping["deaths"]]
    else:
        covid["deaths"] = 0

    covid["district"] = covid["district"].map(normalize_district_name)
    covid["date"] = pd.to_datetime(covid["date"], errors="coerce")
    if covid["date"].notna().sum() == 0:
        # Snapshot-style files (e.g., district_level_latest) may not carry per-row dates.
        fallback_date = pd.Timestamp(covid_path.stat().st_mtime, unit="s").normalize()
        covid["date"] = fallback_date
        print(
            f"[WARN] No usable date rows in {covid_path.name}; "
            f"using file-modified date {fallback_date.date()} for all records."
        )

    covid["cases"] = pd.to_numeric(covid["cases"], errors="coerce").fillna(0).clip(lower=0)
    covid["deaths"] = pd.to_numeric(covid["deaths"], errors="coerce").fillna(0).clip(lower=0)
    covid = covid.dropna(subset=["district", "date"])

    valid_set = set(valid_districts.astype(str))
    covid = covid[covid["district"].isin(valid_set)].copy()
    return covid[["date", "district", "cases", "deaths"]]


def daily_to_weekly(covid_daily: pd.DataFrame, districts: pd.Series) -> pd.DataFrame:
    """Aggregate daily district-level COVID data to week starting Monday."""
    df = covid_daily.copy()
    if df.empty:
        raise ValueError("COVID daily dataset is empty after cleaning/filtering.")
    df["week"] = df["date"] - pd.to_timedelta(df["date"].dt.weekday, unit="D")
    weekly = (
        df.groupby(["week", "district"], as_index=False)[["cases", "deaths"]]
        .sum()
        .sort_values(["week", "district"])
    )

    all_weeks = pd.date_range(weekly["week"].min(), weekly["week"].max(), freq="W-MON")
    full_index = pd.MultiIndex.from_product(
        [all_weeks, sorted(districts.unique())], names=["week", "district"]
    )
    weekly = (
        weekly.set_index(["week", "district"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    return weekly


def merge_weekly_with_population(weekly: pd.DataFrame, pop: pd.DataFrame) -> pd.DataFrame:
    merged = weekly.merge(pop, on="district", how="left", validate="many_to_one")
    missing = merged[merged["total_population"].isna()]["district"].unique().tolist()
    if missing:
        raise ValueError(f"Population missing for districts: {missing}")
    return merged


def ensure_all_districts_present(df: pd.DataFrame, expected_districts: pd.Series) -> None:
    got = set(df["district"].unique())
    expected = set(expected_districts.unique())
    missing = sorted(expected - got)
    extra = sorted(got - expected)
    print(f"[CHECK] Missing districts in dataset: {missing}")
    print(f"[CHECK] Extra districts in dataset: {extra}")
