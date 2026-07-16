"""Leakage-safe preprocessing, splitting, model search, and threshold selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

RANDOM_STATE = 42


@dataclass(frozen=True)
class DataSplit:
    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series
    ids_train: pd.Series
    ids_validation: pd.Series
    ids_test: pd.Series


def split_modeling_data(frame: pd.DataFrame) -> DataSplit:
    if "id" not in frame or "churn" not in frame:
        raise ValueError("Modeling data must contain id and churn")
    ids = frame["id"].copy()
    y = frame["churn"].astype(int).copy()
    X = frame.drop(columns=["id", "churn"])
    train_val_idx, test_idx = train_test_split(
        np.arange(len(frame)), test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    train_idx, validation_idx = train_test_split(
        train_val_idx,
        test_size=0.25,
        stratify=y.iloc[train_val_idx],
        random_state=RANDOM_STATE,
    )
    return DataSplit(
        X.iloc[train_idx].copy(), X.iloc[validation_idx].copy(), X.iloc[test_idx].copy(),
        y.iloc[train_idx].copy(), y.iloc[validation_idx].copy(), y.iloc[test_idx].copy(),
        ids.iloc[train_idx].copy(), ids.iloc[validation_idx].copy(), ids.iloc[test_idx].copy(),
    )


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [column for column in X.columns if column not in categorical]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True))])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])


def _pipeline(X: pd.DataFrame, model: object) -> Pipeline:
    return Pipeline([("preprocessor", build_preprocessor(X)), ("model", model)])


def training_scale_pos_weight(y: pd.Series | np.ndarray) -> float:
    labels = np.asarray(y)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("Both classes are required to compute scale_pos_weight")
    return float(negatives / positives)


def _xgboost_classifier(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=0,
    )


def select_candidate(validation: dict[str, dict[str, object]], names: list[str]) -> str:
    """Choose from validation metrics only; no test data is accepted by this interface."""
    return max(
        names,
        key=lambda name: (
            validation[name]["recall"],
            validation[name]["f1"],
            validation[name]["precision"],
            validation[name]["threshold"],
        ),
    )


def fit_candidates(X: pd.DataFrame, y: pd.Series) -> tuple[dict[str, Pipeline], dict[str, dict[str, object]]]:
    """Fit a dummy model and tune four candidates on training data only."""
    models: dict[str, Pipeline] = {}
    details: dict[str, dict[str, object]] = {}
    dummy = _pipeline(X, DummyClassifier(strategy="prior"))
    dummy.fit(X, y)
    models["dummy"] = dummy
    details["dummy"] = {"best_params": {}, "cv_average_precision": None}

    negative_positive_ratio = training_scale_pos_weight(y)
    specs = {
        "standard_random_forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__n_estimators": [250, 400], "model__max_depth": [None, 12, 20],
                "model__min_samples_leaf": [1, 3, 6], "model__max_features": ["sqrt", 0.5],
            },
        ),
        "class_weighted_random_forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__n_estimators": [250, 400], "model__max_depth": [None, 12, 20],
                "model__min_samples_leaf": [1, 3, 6], "model__max_features": ["sqrt", 0.5],
                "model__class_weight": ["balanced", "balanced_subsample"],
            },
        ),
        "balanced_random_forest": (
            BalancedRandomForestClassifier(
                random_state=RANDOM_STATE, n_jobs=1, replacement=True, bootstrap=True
            ),
            {
                "model__n_estimators": [250, 400], "model__max_depth": [None, 12, 20],
                "model__min_samples_leaf": [1, 3, 6], "model__max_features": ["sqrt", 0.5],
                "model__sampling_strategy": ["all", 0.75],
            },
        ),
        "xgboost": (
            _xgboost_classifier(negative_positive_ratio),
            {
                "model__n_estimators": [200, 400, 650],
                "model__max_depth": [3, 5, 7],
                "model__learning_rate": [0.03, 0.06, 0.10],
                "model__subsample": [0.75, 0.90, 1.0],
                "model__colsample_bytree": [0.70, 0.85, 1.0],
                "model__min_child_weight": [1, 5, 10],
            },
        ),
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    for name, (estimator, parameters) in specs.items():
        search = RandomizedSearchCV(
            _pipeline(X, estimator), parameters, n_iter=8, scoring="average_precision",
            cv=cv, n_jobs=-1, random_state=RANDOM_STATE, refit=True, verbose=1,
        )
        search.fit(X, y)
        models[name] = search.best_estimator_
        details[name] = {
            "best_params": search.best_params_,
            "cv_average_precision": float(search.best_score_),
        }
        if name == "xgboost":
            details[name]["training_scale_pos_weight"] = negative_positive_ratio
    return models, details


def select_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    minimum_accuracy: float = 0.85,
) -> tuple[float, list[dict[str, float]]]:
    rows: list[dict[str, float]] = []
    for threshold in np.round(np.arange(0.01, 1.00, 0.01), 2):
        predicted = (probabilities >= threshold).astype(int)
        rows.append({
            "threshold": float(threshold),
            "accuracy": float(accuracy_score(y_true, predicted)),
            "precision": float(precision_score(y_true, predicted, zero_division=0)),
            "recall": float(recall_score(y_true, predicted, zero_division=0)),
            "f1": float(f1_score(y_true, predicted, zero_division=0)),
        })
    eligible = [row for row in rows if row["accuracy"] >= minimum_accuracy]
    if not eligible:
        raise ValueError(f"No threshold satisfies minimum accuracy {minimum_accuracy:.3f}")
    best = max(eligible, key=lambda row: (row["recall"], row["f1"], row["precision"], row["threshold"]))
    return best["threshold"], rows
