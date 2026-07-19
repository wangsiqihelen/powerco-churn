from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def client_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "id": ["a", "b", "c"],
        "churn": [0, 1, 0],
        "channel_sales": ["web", "agent", "web"],
        "origin_up": ["x", "y", "x"],
        "has_gas": ["f", "t", "f"],
        "date_activ": ["2014-01-01", "2013-01-01", "2012-01-01"],
        "date_end": ["2016-06-01", "2016-07-01", "2016-08-01"],
        "date_modif_prod": ["2015-01-01", "2015-02-01", "2015-03-01"],
        "date_renewal": ["2015-06-01", "2015-07-01", "2015-08-01"],
        "forecast_cons_12m": [10.0, 20.0, 30.0],
        "forecast_price_energy_off_peak": [0.1, 0.2, 0.3],
        "forecast_meter_rent_12m": [1.0, 2.0, 3.0],
        "margin_net_pow_ele": [10.0, 20.0, 30.0],
    })


@pytest.fixture
def price_frame() -> pd.DataFrame:
    rows = []
    for customer, months in {"a": range(1, 13), "b": range(2, 13), "c": range(1, 13)}.items():
        for month in months:
            rows.append({
                "id": customer,
                "price_date": f"2015-{month:02d}-01",
                "price_off_peak_var": float(month),
                "price_peak_var": float(month) / 2,
                "price_mid_peak_var": float(month) / 3,
                "price_off_peak_fix": float(month) * 2,
                "price_peak_fix": float(month),
                "price_mid_peak_fix": float(month) / 2,
            })
    return pd.DataFrame(rows)
