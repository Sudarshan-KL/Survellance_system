from __future__ import annotations

import pandas as pd

from surveillance.historical_surveillance import generate_52_week_surveillance_dataset


def test_generate_52_week_dataset_shape_and_non_negative() -> None:
    pop = pd.DataFrame(
        {
            "district": ["Bagalkote", "Mysore"],
            "total_population": [1889752.0, 3001127.0],
        }
    )
    covid_snapshot = pd.DataFrame(
        {
            "week": [pd.Timestamp("2026-02-23"), pd.Timestamp("2026-02-23")],
            "district": ["Bagalkote", "Mysore"],
            "cases": [120, 260],
            "deaths": [2, 4],
            "total_population": [1889752.0, 3001127.0],
        }
    )

    facility, district, alerts = generate_52_week_surveillance_dataset(covid_snapshot, pop, seed=42)
    assert len(facility) == 2 * 4 * 7 * 52
    assert len(district) == 2 * 7 * 52
    assert (facility["cases"] >= 0).all()
    assert (facility["deaths"] >= 0).all()
    assert (facility["cases"] >= facility["deaths"]).all()
    assert alerts["week"].nunique() == 52

