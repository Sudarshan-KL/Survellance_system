from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from surveillance.fhir_export import to_fhir_bundle
from surveillance.idsp_codes import IDSP_DISEASE_CODES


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


def _load_csv(path: Path, parse_dates: Optional[List[str]] = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, parse_dates=parse_dates)


@lru_cache(maxsize=1)
def load_state() -> dict:
    base = Path(".")
    facility = _load_csv(base / "karnataka_surveillance_52w_facility.csv", parse_dates=["week"])
    district = _load_csv(base / "karnataka_surveillance_52w_district.csv", parse_dates=["week"])
    alerts = _load_csv(base / "karnataka_surveillance_52w_alerts.csv", parse_dates=["week"])
    pop = _load_csv(base / "karnataka_district_population_2011.csv")

    for df in [facility, district, alerts, pop]:
        if "district" in df.columns:
            df["district"] = df["district"].map(normalize_district_name)

    pop["total_population"] = pd.to_numeric(pop["total_population"], errors="coerce")
    district = district.merge(pop[["district", "total_population"]], on="district", how="left", validate="many_to_one")

    return {"facility": facility, "district": district, "alerts": alerts, "population": pop}


def _filter_range(df: pd.DataFrame, week_start: Optional[str], week_end: Optional[str]) -> pd.DataFrame:
    out = df.copy()
    if week_start is not None:
        out = out[out["week"] >= pd.Timestamp(week_start)]
    if week_end is not None:
        out = out[out["week"] <= pd.Timestamp(week_end)]
    return out


def _add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    at_risk_frac = {
        "COVID-19": 1.00,
        "Dengue": 0.75,
        "Malaria": 0.70,
        "Diarrhea": 0.85,
        "ARI": 0.80,
        "TB": 0.35,
        "Measles": 0.25,
    }
    out["incidence_rate"] = np.where(
        out["total_population"] > 0,
        (out["cases"] / out["total_population"]) * 100000.0,
        0.0,
    )
    out["population_at_risk"] = out["disease"].map(at_risk_frac).fillna(0.8) * out["total_population"]
    out["attack_rate"] = np.where(
        out["population_at_risk"] > 0,
        (out["cases"] / out["population_at_risk"]) * 100.0,
        0.0,
    )
    out["cfr"] = np.where(out["cases"] > 0, (out["deaths"] / out["cases"]) * 100.0, 0.0)
    return out


app = FastAPI(title="Karnataka IDSP Surveillance API", version="1.0.0")


@app.get("/health")
def health() -> dict:
    try:
        state = load_state()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=f"Missing file: {exc}") from exc
    return {
        "status": "ok",
        "facility_rows": int(len(state["facility"])),
        "district_rows": int(len(state["district"])),
        "alerts_rows": int(len(state["alerts"])),
    }


@app.get("/meta")
def meta() -> dict:
    state = load_state()
    district = state["district"]
    facility = state["facility"]
    alerts = state["alerts"]
    return {
        "diseases": sorted(district["disease"].dropna().unique().tolist()),
        "districts": sorted(district["district"].dropna().unique().tolist()),
        "facilities": sorted(facility["facility"].dropna().unique().tolist()),
        "alert_levels": sorted(alerts["alert_level"].dropna().unique().tolist()),
        "week_start": str(district["week"].min().date()),
        "week_end": str(district["week"].max().date()),
        "idsp_codes": IDSP_DISEASE_CODES,
    }


@app.get("/surveillance")
def surveillance(
    disease: Optional[List[str]] = Query(default=None),
    district: Optional[str] = None,
    facility: Optional[List[str]] = Query(default=None),
    week_start: Optional[str] = None,
    week_end: Optional[str] = None,
    limit: int = 2000,
) -> List[dict]:
    df = load_state()["facility"].copy()
    df = _filter_range(df, week_start, week_end)
    if disease:
        df = df[df["disease"].isin(disease)]
    if district:
        df = df[df["district"] == normalize_district_name(district)]
    if facility:
        df = df[df["facility"].isin(facility)]
    df = df.sort_values(["week", "district", "facility", "disease"]).head(limit)
    return df.to_dict(orient="records")


@app.get("/alerts")
def alerts(
    disease: Optional[List[str]] = Query(default=None),
    district: Optional[str] = None,
    alert_level: Optional[List[str]] = Query(default=None),
    week_start: Optional[str] = None,
    week_end: Optional[str] = None,
    limit: int = 2000,
) -> List[dict]:
    df = load_state()["alerts"].copy()
    df = _filter_range(df, week_start, week_end)
    if disease:
        df = df[df["disease"].isin(disease)]
    if district:
        df = df[df["district"] == normalize_district_name(district)]
    if alert_level:
        df = df[df["alert_level"].isin(alert_level)]
    df = df.sort_values(["week", "district", "disease"]).head(limit)
    return df.to_dict(orient="records")


@app.get("/export/pform")
def export_pform(
    week_start: Optional[str] = None,
    week_end: Optional[str] = None,
    district: Optional[str] = None,
    disease: Optional[List[str]] = Query(default=None),
) -> List[dict]:
    state = load_state()
    d = state["district"].copy()
    a = state["alerts"].copy()
    d = _filter_range(d, week_start, week_end)
    a = _filter_range(a, week_start, week_end)
    if district:
        dist = normalize_district_name(district)
        d = d[d["district"] == dist]
        a = a[a["district"] == dist]
    if disease:
        d = d[d["disease"].isin(disease)]
        a = a[a["disease"].isin(disease)]

    sev = (
        a.groupby(["week", "district", "disease"], as_index=False)["alert_level"]
        .apply(lambda s: sorted(s, key=lambda x: {"Normal": 0, "Yellow": 1, "Orange": 2, "Red": 3}.get(x, 0), reverse=True)[0])
    )
    out = d.merge(sev, on=["week", "district", "disease"], how="left")
    out["alert_level"] = out["alert_level"].fillna("Normal")
    out = _add_metrics(out)
    out["disease_code"] = out["disease"].map(IDSP_DISEASE_CODES).fillna("IDSP-UNK")
    cols = [
        "week", "district", "disease_code", "disease", "cases", "deaths",
        "incidence_rate", "attack_rate", "cfr", "alert_level",
    ]
    return out[cols].sort_values(["week", "district", "disease"]).to_dict(orient="records")


@app.get("/export/fhir")
def export_fhir(
    week_start: Optional[str] = None,
    week_end: Optional[str] = None,
    district: Optional[str] = None,
    disease: Optional[List[str]] = Query(default=None),
) -> dict:
    rows = export_pform(week_start=week_start, week_end=week_end, district=district, disease=disease)
    df = pd.DataFrame(rows)
    if df.empty:
        return {"resourceType": "Bundle", "type": "collection", "entry": []}
    return to_fhir_bundle(df.rename(columns={"week": "week"}))

