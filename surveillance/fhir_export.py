from __future__ import annotations

from typing import Dict, List

import pandas as pd

from .idsp_codes import IDSP_DISEASE_CODES


def _obs_resource(subject_ref: str, effective_date: str, disease: str, metric_code: str, value: float) -> Dict:
    return {
        "resourceType": "Observation",
        "status": "final",
        "code": {
            "coding": [
                {"system": "https://idsp.gov.in/codebook", "code": metric_code, "display": disease}
            ]
        },
        "subject": {"reference": subject_ref},
        "effectiveDateTime": effective_date,
        "valueQuantity": {"value": float(value)},
    }


def _flag_resource(subject_ref: str, effective_date: str, level: str) -> Dict:
    severity_map = {"Normal": "low", "Yellow": "moderate", "Orange": "high", "Red": "high"}
    return {
        "resourceType": "Flag",
        "status": "active",
        "category": [{"text": "outbreak-alert"}],
        "code": {"text": f"Alert level: {level}"},
        "subject": {"reference": subject_ref},
        "period": {"start": effective_date},
        "extension": [{"url": "severity", "valueCode": severity_map.get(level, "low")}],
    }


def to_fhir_bundle(df: pd.DataFrame) -> Dict:
    """Convert surveillance rows into a simplified FHIR Bundle."""
    entries: List[Dict] = []
    for row in df.itertuples(index=False):
        disease_code = IDSP_DISEASE_CODES.get(row.disease, "IDSP-UNK")
        subject_ref = f"Location/{row.district}"
        effective_date = pd.Timestamp(row.week).strftime("%Y-%m-%d")

        entries.append({"resource": _obs_resource(subject_ref, effective_date, row.disease, f"{disease_code}-CASES", row.cases)})
        entries.append({"resource": _obs_resource(subject_ref, effective_date, row.disease, f"{disease_code}-DEATHS", row.deaths)})
        if hasattr(row, "alert_level"):
            entries.append({"resource": _flag_resource(subject_ref, effective_date, row.alert_level)})

    return {"resourceType": "Bundle", "type": "collection", "entry": entries}

