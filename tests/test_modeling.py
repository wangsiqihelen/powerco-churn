from __future__ import annotations

import numpy as np
import pandas as pd
from powerco_churn.modeling import (
    _pipeline,
    _xgboost_classifier,
    select_candidate,
    select_threshold,
    split_modeling_data,
    training_scale_pos_weight,
)
from sklearn.ensemble import RandomForestClassifier


def test_split_is_reproducible_stratified_and_disjoint():
    frame = pd.DataFrame({
        "id": [f"id-{i}" for i in range(200)],
        "number": np.arange(200),
        "category": ["a", "b"] * 100,
        "churn": [0] * 180 + [1] * 20,
    })
    first, second = split_modeling_data(frame), split_modeling_data(frame)
    assert first.ids_test.tolist() == second.ids_test.tolist()
    groups = [set(first.ids_train), set(first.ids_validation), set(first.ids_test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert abs(first.y_test.mean() - frame["churn"].mean()) < 0.01
    assert "id" not in first.X_train and "churn" not in first.X_train


def test_preprocessing_accepts_unseen_categories_and_missing_values():
    X = pd.DataFrame({"number": [1.0, np.nan, 3.0, 4.0], "category": ["a", "b", "a", "b"]})
    y = pd.Series([0, 1, 0, 1])
    model = _pipeline(X, RandomForestClassifier(n_estimators=10, random_state=42))
    model.fit(X, y)
    probabilities = model.predict_proba(pd.DataFrame({"number": [np.nan], "category": ["new"]}))
    assert probabilities.shape == (1, 2)


def test_threshold_selection_maximizes_recall_subject_to_accuracy_floor():
    y = np.array([0, 0, 0, 0, 1, 1])
    probabilities = np.array([0.05, 0.10, 0.20, 0.60, 0.40, 0.80])
    threshold, rows = select_threshold(y, probabilities, minimum_accuracy=5 / 6)
    chosen = next(row for row in rows if row["threshold"] == threshold)
    assert chosen["accuracy"] >= 5 / 6
    assert chosen["recall"] == max(row["recall"] for row in rows if row["accuracy"] >= 5 / 6)


def test_xgboost_class_weight_uses_supplied_training_labels_only():
    training_y = pd.Series([0] * 9 + [1] * 3)
    assert training_scale_pos_weight(training_y) == 3.0


def test_xgboost_is_deterministic_with_fixed_seed():
    X = np.arange(40, dtype=float).reshape(20, 2)
    y = np.array([0, 1] * 10)
    first = _xgboost_classifier(1.0).set_params(n_estimators=20, max_depth=2)
    second = _xgboost_classifier(1.0).set_params(n_estimators=20, max_depth=2)
    first.fit(X, y)
    second.fit(X, y)
    np.testing.assert_allclose(first.predict_proba(X), second.predict_proba(X))


def test_candidate_selection_accepts_validation_metrics_only():
    validation = {
        "a": {"recall": 0.30, "f1": 0.25, "precision": 0.22, "threshold": 0.5},
        "b": {"recall": 0.40, "f1": 0.20, "precision": 0.15, "threshold": 0.6},
    }
    assert select_candidate(validation, ["a", "b"]) == "b"
