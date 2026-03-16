# merge_karnataka_geo_population.py
# Purpose: Clean Karnataka district GeoJSON, standardize district names, merge 2011 population,
# and export map-ready GeoJSON for choropleth use.

from __future__ import annotations

import re
import sys
from difflib import get_close_matches
from pathlib import Path
from typing import Dict, Iterable, Set, Tuple

import geopandas as gpd
import pandas as pd


# -----------------------------
# Config
# -----------------------------
GEOJSON_IN = "KARNATAKA_DISTRICTS.geojson"
POP_CSV_IN = "karnataka_district_population_2011.csv"
GEOJSON_OUT = "karnataka_districts_with_population.geojson"
TARGET_CRS = "EPSG:4326"


# Known historical/alternate district spellings.
# Kept minimal and targeted to Karnataka naming differences.
ALIAS_MAP: Dict[str, str] = {
    "bangalore": "bengaluru",
    "bangalore rural": "bengaluru rural",
    "bangalore urban": "bengaluru",
    "bagalkot": "bagalkote",
    "belgaum": "belagavi",
    "bellary": "ballari",
    "gulbarga": "kalaburagi",
    "bijapur": "vijayapura",
    "chikmagalur": "chikkamagaluru",
    "shimoga": "shivamogga",
}


# -----------------------------
# Utilities
# -----------------------------
def normalize_name(name: str) -> str:
    """Normalize district names for robust joining."""
    if pd.isna(name):
        return ""

    s = str(name).strip().lower()

    # Basic cleanup
    s = s.replace("&", " and ")
    s = re.sub(r"[^\w\s]", " ", s)     # remove punctuation
    s = re.sub(r"\s+", " ", s).strip() # collapse spaces

    # Remove common administrative suffix/prefix noise if present
    # (kept conservative to avoid accidental over-normalization)
    s = re.sub(r"\bdistrict\b", "", s).strip()
    s = re.sub(r"\s+", " ", s).strip()

    # Apply known alias mapping
    s = ALIAS_MAP.get(s, s)
    return s


def suggest_matches(missing: Iterable[str], candidates: Iterable[str], cutoff: float = 0.80) -> Dict[str, str]:
    """Suggest likely name matches for unresolved districts."""
    candidate_list = sorted(set(candidates))
    suggestions = {}
    for m in sorted(set(missing)):
        hits = get_close_matches(m, candidate_list, n=1, cutoff=cutoff)
        suggestions[m] = hits[0] if hits else ""
    return suggestions


# -----------------------------
# Loaders
# -----------------------------
def load_and_clean_geo(path: Path) -> gpd.GeoDataFrame:
    """Load district GeoJSON, standardize columns/names, enforce CRS, and keep required fields."""
    gdf = gpd.read_file(path)

    if "dtname" not in gdf.columns:
        raise ValueError("GeoJSON missing required column: 'dtname'")

    # Optional state-level guard if stname exists
    if "stname" in gdf.columns:
        state_norm = gdf["stname"].astype(str).str.strip().str.upper()
        gdf = gdf[state_norm == "KARNATAKA"].copy()

    # Keep only district + geometry (as requested)
    gdf = gdf[["dtname", "geometry"]].copy()
    gdf = gdf.rename(columns={"dtname": "district"})

    # Standardize district names
    gdf["district"] = gdf["district"].astype(str).str.strip()
    gdf["district_norm"] = gdf["district"].map(normalize_name)

    # Geometry hygiene for downstream mapping
    gdf = gdf[~gdf.geometry.isna()].copy()
    gdf = gdf[gdf.is_valid | gdf.geometry.notna()].copy()
    # If invalid geometries exist, attempt fix (buffer(0) is widely supported)
    invalid_mask = ~gdf.is_valid
    if invalid_mask.any():
        gdf.loc[invalid_mask, "geometry"] = gdf.loc[invalid_mask, "geometry"].buffer(0)

    # Ensure WGS84
    if gdf.crs is None:
        gdf = gdf.set_crs(TARGET_CRS)
    elif gdf.crs.to_string().upper() != TARGET_CRS:
        gdf = gdf.to_crs(TARGET_CRS)

    # Deduplicate by normalized name if needed
    before = len(gdf)
    gdf = gdf.drop_duplicates(subset=["district_norm"]).copy()
    after = len(gdf)
    if after < before:
        print(f"[INFO] GeoJSON duplicates removed by district_norm: {before - after}")

    return gdf


def load_and_clean_population(path: Path) -> pd.DataFrame:
    """Load population CSV, clean district names and numeric population."""
    pop = pd.read_csv(path)

    required_cols = {"district", "total_population"}
    missing_cols = required_cols - set(pop.columns)
    if missing_cols:
        raise ValueError(f"Population CSV missing required columns: {sorted(missing_cols)}")

    pop = pop[["district", "total_population"]].copy()
    pop["district"] = pop["district"].astype(str).str.strip()
    pop["district_norm"] = pop["district"].map(normalize_name)

    pop["total_population"] = (
        pop["total_population"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    pop["total_population"] = pd.to_numeric(pop["total_population"], errors="coerce")

    # Drop duplicate normalized keys conservatively (keep first non-null population)
    pop = pop.sort_values(by="total_population", na_position="last").drop_duplicates(
        subset=["district_norm"], keep="first"
    )

    return pop


# -----------------------------
# Merge + Validation
# -----------------------------
def merge_and_validate(gdf: gpd.GeoDataFrame, pop: pd.DataFrame) -> gpd.GeoDataFrame:
    geo_keys: Set[str] = set(gdf["district_norm"])
    pop_keys: Set[str] = set(pop["district_norm"])

    missing_in_pop = sorted(geo_keys - pop_keys)
    missing_in_geo = sorted(pop_keys - geo_keys)

    print("\n[DIAGNOSTIC] Missing districts")
    print(f"- In population (present in geo, absent in pop): {len(missing_in_pop)}")
    if missing_in_pop:
        print(" ", missing_in_pop)
        print("  Suggestions:", suggest_matches(missing_in_pop, pop_keys))

    print(f"- In geojson (present in pop, absent in geo): {len(missing_in_geo)}")
    if missing_in_geo:
        print(" ", missing_in_geo)
        print("  Suggestions:", suggest_matches(missing_in_geo, geo_keys))

    merged = gdf.merge(
        pop[["district_norm", "total_population"]],
        on="district_norm",
        how="left",
        validate="1:1",
    )

    # Keep clean output columns
    merged = merged[["district", "total_population", "geometry"]].copy()

    # Final diagnostics
    final_count = merged["district"].nunique()
    null_pop = merged["total_population"].isna().sum()

    print("\n[DIAGNOSTIC] Final validation")
    print(f"- Final district count: {final_count}")
    print(f"- Districts with missing population after merge: {null_pop}")

    # IDSP Karnataka districts expected count
    if final_count != 30:
        print(f"[WARN] Expected 30 districts, found {final_count}. Review boundary/input versions.")

    if null_pop > 0:
        missing_names = merged.loc[merged["total_population"].isna(), "district"].tolist()
        print(f"[WARN] Population missing for: {missing_names}")

    return merged


def apply_explicit_name_normalization(
    geo: gpd.GeoDataFrame, pop: pd.DataFrame
) -> Tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Apply user-requested explicit district name normalization before merge."""
    # GeoJSON -> Census naming alignment
    name_corrections = {
        "Chamarajanagara": "Chamarajanagar",
        "Mysuru": "Mysore",
        "Tumakuru": "Tumkur",
    }

    geo = geo.copy()
    pop = pop.copy()

    geo["district"] = geo["district"].replace(name_corrections)

    # Normalize presentation and whitespace on both sources
    geo["district"] = geo["district"].astype(str).str.strip().str.title()
    pop["district"] = pop["district"].astype(str).str.strip().str.title()

    # Recompute normalized keys after explicit corrections
    geo["district_norm"] = geo["district"].map(normalize_name)
    pop["district_norm"] = pop["district"].map(normalize_name)

    return geo, pop


def main() -> None:
    base = Path(".")
    geo_path = base / GEOJSON_IN
    pop_path = base / POP_CSV_IN
    out_path = base / GEOJSON_OUT

    if not geo_path.exists():
        raise FileNotFoundError(f"Missing file: {geo_path}")
    if not pop_path.exists():
        raise FileNotFoundError(f"Missing file: {pop_path}")

    gdf = load_and_clean_geo(geo_path)
    pop = load_and_clean_population(pop_path)
    gdf, pop = apply_explicit_name_normalization(gdf, pop)
    merged = merge_and_validate(gdf, pop)

    # Save GeoJSON (WGS84 for web mapping)
    merged = merged.to_crs(TARGET_CRS)
    merged.to_file(out_path, driver="GeoJSON")

    print(f"\n[SUCCESS] Saved: {out_path.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)
