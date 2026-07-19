from __future__ import annotations

import numpy as np
import pandas as pd
from powerco_churn.data import build_features
from powerco_churn.feature_candidates import (
    CANDIDATE_FEATURE_GROUPS,
    build_candidate_feature_groups,
    combine_candidate_groups,
)


def test_candidate_groups_are_deterministic_target_free_and_customer_keyed(
    client_frame, price_frame
):
    baseline, _ = build_features(client_frame, price_frame, production_feature_groups=[])
    client_without_target = client_frame.drop(columns="churn")
    first = build_candidate_feature_groups(client_without_target, price_frame, baseline)
    second = build_candidate_feature_groups(client_without_target, price_frame, baseline)
    assert set(first) == set(CANDIDATE_FEATURE_GROUPS)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])
        assert first[name]["id"].tolist() == baseline["id"].tolist()
        assert first[name]["id"].is_unique


def test_margin_and_event_features_preserve_sign(client_frame, price_frame):
    baseline, _ = build_features(client_frame, price_frame, production_feature_groups=[])
    groups = build_candidate_feature_groups(client_frame, price_frame, baseline)
    margin = groups["margin_tenure"]["margin_per_tenure_year"]
    assert np.isfinite(margin).all()
    event = groups["event_timing"].set_index("id")
    expected = (
        pd.to_datetime(client_frame.set_index("id")["date_modif_prod"])
        - pd.to_datetime(client_frame.set_index("id")["date_renewal"])
    ).dt.days
    pd.testing.assert_series_equal(
        event["days_product_modification_after_renewal"],
        expected,
        check_names=False,
    )
    expected_contract = (
        pd.to_datetime(client_frame.set_index("id")["date_end"])
        - pd.to_datetime(client_frame.set_index("id")["date_renewal"])
    ).dt.days
    pd.testing.assert_series_equal(
        event["days_renewal_to_contract_end"],
        expected_contract,
        check_names=False,
    )
    assert event["days_product_modification_after_renewal"].lt(0).all()
    assert event["days_renewal_to_contract_end"].gt(0).all()

    zero_denominator = baseline.iloc[[0]].copy()
    zero_denominator["customer_tenure_days"] = -365
    zero_group = build_candidate_feature_groups(
        client_frame.iloc[[0]],
        price_frame.loc[price_frame["id"].eq("a")],
        zero_denominator,
        requested_groups=["margin_tenure"],
    )
    assert np.isnan(zero_group["margin_tenure"]["margin_per_tenure_year"].iloc[0])


def test_price_slope_and_august_boundary_are_exact(client_frame, price_frame):
    baseline, _ = build_features(client_frame, price_frame, production_feature_groups=[])
    groups = build_candidate_feature_groups(client_frame, price_frame, baseline)
    trends = groups["price_trends"].set_index("id")
    assert np.isclose(trends.loc["a", "price_off_peak_var_monthly_slope"], 1.0)
    assert np.isclose(
        trends.loc["a", "price_off_peak_var_post_aug_mean_minus_pre_aug_mean"],
        np.mean([8, 9, 10, 11, 12]) - np.mean([1, 2, 3, 4, 5, 6, 7]),
    )
    assert np.isclose(
        trends.loc["a", "price_off_peak_var_mean_3m_minus_mean_12m"],
        np.mean([10, 11, 12]) - np.mean(range(1, 13)),
    )

    one_month = price_frame.loc[
        ~price_frame["id"].eq("c") | price_frame["price_date"].eq("2015-01-01")
    ]
    one_month_groups = build_candidate_feature_groups(
        client_frame,
        one_month,
        baseline,
        requested_groups=["price_trends"],
    )
    assert np.isnan(
        one_month_groups["price_trends"]
        .set_index("id")
        .loc["c", "price_off_peak_var_monthly_slope"]
    )


def test_tariff_structure_and_coverage_categories(client_frame, price_frame):
    modified = price_frame.copy()
    modified.loc[modified["id"].eq("a"), ["price_peak_var", "price_mid_peak_var"]] = 0
    modified.loc[modified["id"].eq("b"), "price_mid_peak_var"] = 0
    modified.loc[modified["id"].eq("c"), "price_peak_var"] = 0
    three_period = price_frame.loc[price_frame["id"].eq("a")].assign(id="d")
    outside_year = price_frame.loc[
        price_frame["id"].eq("a") & price_frame["price_date"].eq("2015-01-01")
    ].assign(id="e", price_date="2014-12-01")
    modified = pd.concat([modified, three_period, outside_year], ignore_index=True)
    baseline = pd.DataFrame({"id": ["a", "b", "c", "d", "e"]})
    groups = build_candidate_feature_groups(
        client_frame,
        modified,
        baseline,
        requested_groups=["tariff_structure"],
    )
    tariff = groups["tariff_structure"].set_index("id")
    assert tariff.loc["a", "tariff_structure"] == "off_peak_only"
    assert tariff.loc["b", "tariff_structure"] == "off_peak_plus_peak"
    assert tariff.loc["c", "tariff_structure"] == "mid_without_peak"
    assert tariff.loc["d", "tariff_structure"] == "three_period"
    assert tariff.loc["e", "tariff_structure"] == "unknown"
    assert tariff.loc["a", "active_variable_tariff_periods"] == 1
    assert tariff.loc["e", "active_variable_tariff_periods"] == 0
    assert tariff.loc["a", "has_complete_price_year"]
    assert not tariff.loc["b", "has_complete_price_year"]
    assert not tariff.loc["e", "has_complete_price_year"]
    assert tariff.loc["b", "price_month_count"] == 11
    assert tariff.loc["e", "price_month_count"] == 0


def test_combining_groups_adds_only_requested_columns(client_frame, price_frame):
    baseline, _ = build_features(client_frame, price_frame, production_feature_groups=[])
    groups = build_candidate_feature_groups(client_frame, price_frame, baseline)
    combined = combine_candidate_groups(baseline, groups, ["margin_tenure", "event_timing"])
    assert len(combined.columns) == len(baseline.columns) + 3
    assert "tariff_structure" not in combined
