from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from powerco_churn.analysis import (
    binned_churn_table,
    gain_lift_table,
    paired_bootstrap_intervals,
    paired_prediction_bootstrap_intervals,
    top_fraction_summary,
)


def test_gain_curve_is_monotonic_and_finishes_at_full_capture():
    y = np.array([1, 0, 1, 0, 1, 0, 0, 0, 0, 0])
    probabilities = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    table = gain_lift_table(y, probabilities, groups=5)
    assert table["cumulative_capture"].is_monotonic_increasing
    assert table.iloc[-1]["cumulative_capture"] == 1.0
    assert table.iloc[-1]["cumulative_population_fraction"] == 1.0


def test_top_fraction_uses_exact_capacity_and_stable_ties():
    y = np.array([1, 0, 0, 1])
    probabilities = np.repeat(0.5, 4)
    result = top_fraction_summary(y, probabilities, 0.50)
    assert result["customers"] == 2
    assert result["churners_captured"] == 1
    assert result["capture_rate"] == 0.5


def test_paired_bootstrap_uses_aligned_samples_and_is_deterministic():
    y = np.array([0, 0, 0, 1, 1, 1])
    probabilities = np.array([0.05, 0.10, 0.20, 0.70, 0.80, 0.90])
    first = paired_bootstrap_intervals(y, probabilities, 0.5, probabilities, iterations=200)
    second = paired_bootstrap_intervals(y, probabilities, 0.5, probabilities, iterations=200)
    assert first == second
    assert 0 < first["valid_iterations"] <= 200
    for interval in first["difference_vs_baseline"].values():
        assert interval == {"point_estimate": 0.0, "lower_95": 0.0, "upper_95": 0.0}


def test_bootstrap_rejects_data_with_no_valid_two_class_sample():
    with pytest.raises(ValueError, match="No valid two-class"):
        paired_bootstrap_intervals(
            np.zeros(5, dtype=int), np.zeros(5), 0.5, np.zeros(5), iterations=10
        )


def test_prediction_bootstrap_supports_fold_specific_decisions():
    y = np.array([0, 0, 0, 1, 1, 1])
    probabilities = np.array([0.05, 0.10, 0.20, 0.70, 0.80, 0.90])
    predictions = np.array([0, 0, 0, 1, 1, 1])
    result = paired_prediction_bootstrap_intervals(
        y,
        probabilities,
        predictions,
        probabilities,
        predictions,
        iterations=100,
    )
    for interval in result["difference_vs_baseline"].values():
        assert interval["point_estimate"] == 0.0
        assert interval["lower_95"] == 0.0
        assert interval["upper_95"] == 0.0


def test_binning_is_complete_with_missing_bucket_and_wilson_bounds():
    X = pd.DataFrame({"feature": [1, 2, 3, 4, 5, 6, 7, 8, np.nan, np.nan]})
    y = pd.Series([0, 0, 0, 1, 0, 1, 0, 1, 1, 0])
    table = binned_churn_table(X, y, ["feature"], quantiles=4)
    assert table["customers"].sum() == len(X)
    assert "Missing" in set(table["bin_label"])
    assert table["bin_order"].is_monotonic_increasing
    assert table["lower_95"].between(0, 1).all()
    assert table["upper_95"].between(0, 1).all()
