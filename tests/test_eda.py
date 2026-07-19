from __future__ import annotations

import pandas as pd
from powerco_churn.eda import (
    categorical_churn_summary,
    dataset_overview,
    missingness_summary,
    monthly_price_summary,
    numeric_churn_summary,
    price_zero_share,
    spearman_churn_associations,
)


def test_dataset_overview_reports_cardinality(client_frame, price_frame):
    overview = dataset_overview(client_frame, price_frame)
    assert overview.loc[overview.dataset.eq("client_data"), "unique_customers"].item() == 3
    assert overview.loc[overview.dataset.eq("price_data"), "rows"].item() == len(price_frame)


def test_missingness_distinguishes_nulls_from_literal_missing():
    frame = pd.DataFrame({"a": [1, None], "b": ["MISSING", "x"], "c": [1, 2]})
    result = missingness_summary(frame).set_index("column")
    assert result.loc["a", "null_count"] == 1
    assert result.loc["b", "literal_missing_count"] == 1
    assert "c" not in result.index


def test_categorical_and_numeric_churn_summaries():
    frame = pd.DataFrame(
        {"category": ["a", "a", "b"], "value": [1.0, 3.0, 10.0], "churn": [0, 1, 1]}
    )
    categorical = categorical_churn_summary(frame, ["category"])
    assert categorical.loc[categorical.category.eq("a"), "churn_rate"].item() == 0.5
    numeric = numeric_churn_summary(frame, ["value"])
    assert numeric.loc[numeric.churn.eq(0), "median"].item() == 1.0


def test_associations_and_price_summaries(price_frame):
    frame = pd.DataFrame({"positive": [0, 1, 2, 3], "negative": [3, 2, 1, 0], "churn": [0, 0, 1, 1]})
    associations = spearman_churn_associations(frame)
    assert set(associations.feature) == {"positive", "negative"}
    assert associations.iloc[0].absolute_association > 0
    zero_share = price_zero_share(price_frame)
    assert set(zero_share.feature) == {
        "price_off_peak_var",
        "price_peak_var",
        "price_mid_peak_var",
        "price_off_peak_fix",
        "price_peak_fix",
        "price_mid_peak_fix",
    }
    monthly = monthly_price_summary(price_frame)
    assert monthly["month"].min() == 1
    assert monthly["month"].max() == 12
