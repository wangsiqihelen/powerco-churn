from __future__ import annotations

import pandas as pd
import pytest
from powerco_churn.data import build_dataset, build_features, validate_raw_data


def test_validation_reports_missing_month_without_rejecting_it(client_frame, price_frame):
    metadata = validate_raw_data(client_frame, price_frame)
    assert metadata["clients_missing_january"] == 1
    assert metadata["clients_with_fewer_than_12_price_months"] == 1


def test_duplicate_customer_month_is_rejected(client_frame, price_frame):
    duplicated = pd.concat([price_frame, price_frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate customer-month"):
        validate_raw_data(client_frame, duplicated)


def test_exact_month_delta_does_not_substitute_first_available_month(client_frame, price_frame):
    features, _ = build_features(client_frame, price_frame)
    delta = features.set_index("id")["price_off_peak_var_dec_jan_delta"]
    assert delta["a"] == 11.0
    assert pd.isna(delta["b"])


def test_feature_generation_is_deterministic_and_one_row_per_id(client_frame, price_frame):
    first, _ = build_features(client_frame, price_frame)
    second, _ = build_features(client_frame, price_frame)
    pd.testing.assert_frame_equal(first, second)
    assert first["id"].is_unique
    assert len(first) == len(client_frame)
    assert "tariff_structure" not in first.columns


def test_build_dataset_writes_csv_without_index(tmp_path, client_frame, price_frame):
    client_path, price_path = tmp_path / "client.csv", tmp_path / "price.csv"
    output_path, metadata_path = tmp_path / "modeling.csv", tmp_path / "metadata.json"
    client_frame.to_csv(client_path, index=False)
    price_frame.to_csv(price_path, index=False)
    build_dataset(client_path, price_path, output_path, metadata_path)
    assert output_path.read_text().splitlines()[0].startswith("id,")
    assert "Unnamed: 0" not in pd.read_csv(output_path).columns


def test_build_dataset_can_include_an_explicit_candidate_group(
    tmp_path, client_frame, price_frame
):
    client_path, price_path = tmp_path / "client.csv", tmp_path / "price.csv"
    output_path, metadata_path = tmp_path / "modeling.csv", tmp_path / "metadata.json"
    client_frame.to_csv(client_path, index=False)
    price_frame.to_csv(price_path, index=False)
    output = build_dataset(
        client_path,
        price_path,
        output_path,
        metadata_path,
        production_feature_groups=["tariff_structure"],
    )
    assert "tariff_structure" in output
