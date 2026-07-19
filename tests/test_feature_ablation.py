from __future__ import annotations

import json

import numpy as np
import pandas as pd
from powerco_churn.feature_ablation import (
    AblationConfig,
    choose_feature_groups,
    run_feature_ablation,
)
from powerco_churn.modeling import split_modeling_data


def test_selection_rule_keeps_only_eligible_improvement():
    table = pd.DataFrame(
        [
            {
                "feature_set": "baseline",
                "accuracy": 0.86,
                "recall": 0.30,
                "f1": 0.25,
                "pr_auc": 0.25,
            },
            {
                "feature_set": "baseline_plus_margin_tenure",
                "accuracy": 0.85,
                "recall": 0.32,
                "f1": 0.27,
                "pr_auc": 0.247,
            },
            {
                "feature_set": "baseline_plus_price_trends",
                "accuracy": 0.86,
                "recall": 0.29,
                "f1": 0.26,
                "pr_auc": 0.26,
            },
        ]
    )
    selected, feature_set, passing = choose_feature_groups(table, AblationConfig())
    assert selected == ["margin_tenure"]
    assert feature_set == "baseline_plus_margin_tenure"
    assert passing == ["margin_tenure"]


def test_selection_rule_returns_baseline_when_nothing_improves():
    table = pd.DataFrame(
        [
            {
                "feature_set": "baseline",
                "accuracy": 0.86,
                "recall": 0.30,
                "f1": 0.25,
                "pr_auc": 0.25,
            },
            {
                "feature_set": "baseline_plus_event_timing",
                "accuracy": 0.84,
                "recall": 0.31,
                "f1": 0.25,
                "pr_auc": 0.26,
            },
        ]
    )
    selected, feature_set, passing = choose_feature_groups(table, AblationConfig())
    assert selected == []
    assert feature_set == "baseline"
    assert passing == []


def test_nested_ablation_is_deterministic_and_excludes_test_ids(tmp_path):
    rng = np.random.default_rng(7)
    rows = 120
    churn = np.array([0] * 108 + [1] * 12)
    baseline = pd.DataFrame(
        {
            "id": [f"id-{index}" for index in range(rows)],
            "number": rng.normal(size=rows) + churn,
            "category": np.where(np.arange(rows) % 2, "a", "b"),
            "churn": churn,
        }
    )
    groups = {
        "margin_tenure": pd.DataFrame(
            {"id": baseline.id, "margin_per_tenure_year": rng.normal(size=rows)}
        ),
        "price_trends": pd.DataFrame(
            {
                "id": baseline.id,
                **{
                    f"price_{period}_var_{suffix}": rng.normal(size=rows)
                    for period in ["off_peak", "peak", "mid_peak"]
                    for suffix in [
                        "monthly_slope",
                        "post_aug_mean_minus_pre_aug_mean",
                        "mean_3m_minus_mean_12m",
                    ]
                },
            }
        ),
        "tariff_structure": pd.DataFrame(
            {
                "id": baseline.id,
                "tariff_structure": np.where(np.arange(rows) % 3, "three_period", "off_peak_only"),
                "active_variable_tariff_periods": 1 + np.arange(rows) % 3,
                "price_month_count": 12,
                "has_complete_price_year": True,
            }
        ),
        "event_timing": pd.DataFrame(
            {
                "id": baseline.id,
                "days_product_modification_after_renewal": rng.integers(-100, 100, rows),
                "days_renewal_to_contract_end": rng.integers(100, 500, rows),
            }
        ),
    }
    config = AblationConfig(
        outer_splits=3,
        inner_splits=2,
        n_estimators=5,
        min_samples_leaf=2,
        minimum_accuracy=0.70,
        bootstrap_iterations=25,
        n_jobs=1,
    )
    first = run_feature_ablation(
        baseline, groups, tmp_path / "first_artifacts", tmp_path / "first_figures", config
    )
    second = run_feature_ablation(
        baseline, groups, tmp_path / "second_artifacts", tmp_path / "second_figures", config
    )
    assert first["selection"] == second["selection"]
    first_results = pd.DataFrame(first["results"]).sort_values("feature_set").reset_index(drop=True)
    second_results = pd.DataFrame(second["results"]).sort_values("feature_set").reset_index(drop=True)
    pd.testing.assert_frame_equal(first_results, second_results)

    split = split_modeling_data(baseline)
    oof = pd.read_csv(tmp_path / "first_artifacts/feature_ablation_oof_predictions.csv")
    assert not (set(oof.id) & set(split.ids_test))
    selection = json.loads(
        (tmp_path / "first_artifacts/selected_feature_groups.json").read_text()
    )
    assert selection["selection_scope"] == "development_nested_oof"
    assert selection["test_ids_used_for_selection"] is False
    assert selection["selected_for_full_model_trial"] == bool(
        selection["selected_feature_groups"]
    )
