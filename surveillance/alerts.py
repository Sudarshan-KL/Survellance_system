from __future__ import annotations

import numpy as np
import pandas as pd


def _consecutive_true_streak(series: pd.Series) -> pd.Series:
    values = series.fillna(False).to_numpy()
    out = np.zeros(len(values), dtype=int)
    running = 0
    for i, flag in enumerate(values):
        if bool(flag):
            running += 1
        else:
            running = 0
        out[i] = running
    return pd.Series(out, index=series.index)


def compute_multifacility_cluster_flag(facility_df: pd.DataFrame) -> pd.DataFrame:
    """Flag week-district-disease where >=2 facilities show strong aberration."""
    df = facility_df.copy().sort_values(["district", "disease", "facility", "week"])
    group_cols = ["district", "disease", "facility"]

    df["fac_baseline"] = (
        df.groupby(group_cols)["cases"]
        .transform(lambda s: s.shift(1).rolling(4, min_periods=2).mean())
        .fillna(0.0)
    )
    df["fac_spike"] = df["cases"] >= (1.5 * np.maximum(df["fac_baseline"], 1.0))

    cluster = (
        df.groupby(["week", "district", "disease"], as_index=False)["fac_spike"]
        .sum()
        .rename(columns={"fac_spike": "spiking_facility_count"})
    )
    cluster["multi_facility_cluster"] = cluster["spiking_facility_count"] >= 2
    return cluster[["week", "district", "disease", "spiking_facility_count", "multi_facility_cluster"]]


def assign_alert_levels(detection_df: pd.DataFrame, facility_df: pd.DataFrame) -> pd.DataFrame:
    """Assign Yellow/Orange/Red alert based on baseline deviation and behavior."""
    out = detection_df.copy().sort_values(["district", "disease", "week"])

    out["baseline_8"] = (
        out.groupby(["district", "disease"])["cases"]
        .transform(lambda s: s.shift(1).rolling(8, min_periods=3).median())
        .fillna(0.0)
    )
    out["safe_baseline"] = np.maximum(out["baseline_8"], 1.0)
    out["ratio_to_baseline"] = out["cases"] / out["safe_baseline"]

    above_2x = out["ratio_to_baseline"] >= 2.0
    out["above_2x_streak"] = (
        out.groupby(["district", "disease"], group_keys=False)["ratio_to_baseline"]
        .apply(lambda s: _consecutive_true_streak(s >= 2.0))
        .to_numpy()
    )

    out["is_increasing"] = out.groupby(["district", "disease"])["cases"].diff().fillna(0) > 0
    out["increase_streak"] = (
        out.groupby(["district", "disease"], group_keys=False)["is_increasing"]
        .apply(lambda s: _consecutive_true_streak(s))
        .to_numpy()
    )

    clusters = compute_multifacility_cluster_flag(facility_df)
    out = out.merge(clusters, on=["week", "district", "disease"], how="left")
    out["multi_facility_cluster"] = out["multi_facility_cluster"].fillna(False)
    out["spiking_facility_count"] = out["spiking_facility_count"].fillna(0).astype(int)

    yellow = out["ratio_to_baseline"] >= 1.5
    orange = (above_2x & (out["above_2x_streak"] >= 2)) | out["stat_alert"]
    red = (
        (out["ratio_to_baseline"] >= 3.0)
        | (out["increase_streak"] >= 3)
        | out["multi_facility_cluster"]
    )

    out["alert_level"] = np.select(
        [red, orange, yellow],
        ["Red", "Orange", "Yellow"],
        default="Normal",
    )
    return out.drop(columns=["is_increasing"])
