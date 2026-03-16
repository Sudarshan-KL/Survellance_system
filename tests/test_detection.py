from __future__ import annotations

import pandas as pd

from surveillance.detection import detect_outbreaks


def test_detection_outputs_expected_columns() -> None:
    weeks = pd.date_range("2025-01-06", periods=12, freq="W-MON")
    rows = []
    for w in weeks:
        for f in ["PHC1", "PHC2", "CHC", "District Hospital"]:
            rows.append(
                {
                    "week": w,
                    "district": "Bagalkote",
                    "facility": f,
                    "disease": "Dengue",
                    "cases": 10,
                    "deaths": 0,
                    "total_population": 1889752.0,
                }
            )
    df = pd.DataFrame(rows)
    out = detect_outbreaks(df)
    expected = {
        "ma_mean_5",
        "ma_std_5",
        "alert_moving_avg",
        "ears_mean",
        "ears_std",
        "ears_c1_z",
        "alert_ears_c1",
        "cusum_expected",
        "cusum_stat",
        "alert_cusum",
        "stat_alert",
    }
    assert expected.issubset(set(out.columns))
    assert (out["cusum_stat"] >= 0).all()

