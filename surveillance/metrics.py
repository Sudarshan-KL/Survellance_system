from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


POP_AT_RISK_FRAC: Dict[str, float] = {
    "COVID-19": 1.0,
    "Dengue": 0.75,
    "Malaria": 0.70,
    "Diarrhea": 0.85,
    "ARI": 0.80,
    "TB": 0.35,
    "Measles": 0.25,
}


def add_epidemiological_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["total_population"] = pd.to_numeric(out["total_population"], errors="coerce").fillna(0.0)
    out["cases"] = pd.to_numeric(out["cases"], errors="coerce").fillna(0.0)
    out["deaths"] = pd.to_numeric(out["deaths"], errors="coerce").fillna(0.0)

    out["incidence_rate"] = np.where(
        out["total_population"] > 0,
        (out["cases"] / out["total_population"]) * 100000.0,
        0.0,
    )

    out["population_at_risk"] = out["disease"].map(POP_AT_RISK_FRAC).fillna(0.8) * out["total_population"]
    out["attack_rate"] = np.where(
        out["population_at_risk"] > 0,
        (out["cases"] / out["population_at_risk"]) * 100.0,
        0.0,
    )

    out["case_fatality_rate"] = np.where(
        out["cases"] > 0,
        (out["deaths"] / out["cases"]) * 100.0,
        0.0,
    )
    return out

