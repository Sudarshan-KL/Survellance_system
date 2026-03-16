from __future__ import annotations

import numpy as np
import pandas as pd


def prepare_detection_frame(facility_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to district-disease-week for outbreak detection."""
    agg = (
        facility_df.groupby(["week", "district", "disease"], as_index=False)[["cases", "deaths", "total_population"]]
        .agg({"cases": "sum", "deaths": "sum", "total_population": "first"})
        .sort_values(["district", "disease", "week"])
    )
    return agg


def apply_moving_average_alerts(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    grouped = out.groupby(["district", "disease"], group_keys=False)
    out["ma_mean_5"] = grouped["cases"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    out["ma_std_5"] = grouped["cases"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).std())
    out["ma_std_5"] = out["ma_std_5"].fillna(0.0)
    threshold = out["ma_mean_5"] + 2.0 * out["ma_std_5"]
    out["alert_moving_avg"] = (out["cases"] > threshold) & out["ma_mean_5"].notna()
    return out


def apply_ears_c1_alerts(df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    out = df.copy()
    grouped = out.groupby(["district", "disease"], group_keys=False)
    out["ears_mean"] = grouped["cases"].transform(lambda s: s.shift(1).rolling(window, min_periods=3).mean())
    out["ears_std"] = grouped["cases"].transform(lambda s: s.shift(1).rolling(window, min_periods=3).std())
    safe_std = out["ears_std"].replace(0, np.nan)
    out["ears_c1_z"] = ((out["cases"] - out["ears_mean"]) / safe_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["alert_ears_c1"] = out["ears_c1_z"] > 3.0
    return out


def _cusum_group(group: pd.DataFrame, baseline_window: int, h_mult: float) -> pd.DataFrame:
    g = group.sort_values("week").copy()
    expected = g["cases"].shift(1).rolling(baseline_window, min_periods=3).mean()
    fallback = g["cases"].expanding().mean().shift(1)
    g["cusum_expected"] = expected.fillna(fallback).fillna(0.0)
    baseline_std = g["cases"].shift(1).rolling(baseline_window, min_periods=3).std().fillna(0.0)
    h = np.maximum(h_mult * baseline_std.fillna(0.0), 1.0)

    s_values = []
    prev_s = 0.0
    for obs, exp in zip(g["cases"].to_numpy(), g["cusum_expected"].to_numpy()):
        prev_s = max(0.0, prev_s + (float(obs) - float(exp)))
        s_values.append(prev_s)
    g["cusum_stat"] = s_values
    g["alert_cusum"] = g["cusum_stat"] > h.to_numpy()
    return g


def apply_cusum_alerts(df: pd.DataFrame, baseline_window: int = 5, h_mult: float = 3.0) -> pd.DataFrame:
    out = (
        df.groupby(["district", "disease"], group_keys=False)
        .apply(_cusum_group, baseline_window=baseline_window, h_mult=h_mult)
        .reset_index(drop=True)
    )
    return out


def detect_outbreaks(facility_df: pd.DataFrame) -> pd.DataFrame:
    detected = prepare_detection_frame(facility_df)
    detected = apply_moving_average_alerts(detected)
    detected = apply_ears_c1_alerts(detected, window=7)
    detected = apply_cusum_alerts(detected, baseline_window=5, h_mult=3.0)
    detected["stat_alert"] = (
        detected["alert_moving_avg"] | detected["alert_ears_c1"] | detected["alert_cusum"]
    )
    return detected
