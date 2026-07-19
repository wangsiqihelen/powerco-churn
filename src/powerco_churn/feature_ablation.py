"""Nested out-of-fold ablation for target-free candidate feature groups."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from powerco_churn.analysis import (
    paired_prediction_bootstrap_intervals,
    top_fraction_summary,
)
from powerco_churn.data import build_features
from powerco_churn.feature_candidates import (
    CANDIDATE_FEATURE_GROUPS,
    build_candidate_feature_groups,
    combine_candidate_groups,
)
from powerco_churn.modeling import (
    RANDOM_STATE,
    build_preprocessor,
    select_threshold,
    split_modeling_data,
)
from powerco_churn.reporting import plot_feature_ablation


@dataclass(frozen=True)
class AblationConfig:
    outer_splits: int = 5
    inner_splits: int = 3
    n_estimators: int = 250
    min_samples_leaf: int = 6
    max_features: float = 0.5
    minimum_accuracy: float = 0.85
    pr_auc_tolerance: float = 0.005
    combined_recall_margin: float = 0.005
    bootstrap_iterations: int = 5_000
    random_state: int = RANDOM_STATE
    n_jobs: int = -1


def _screening_pipeline(X: pd.DataFrame, config: AblationConfig) -> Pipeline:
    model = RandomForestClassifier(
        n_estimators=config.n_estimators,
        min_samples_leaf=config.min_samples_leaf,
        max_features=config.max_features,
        max_depth=None,
        class_weight="balanced",
        random_state=config.random_state,
        n_jobs=1,
    )
    return Pipeline(
        [("preprocessor", build_preprocessor(X)), ("model", model)]
    )


def _metrics_from_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, object]:
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    top_decile = top_fraction_summary(y_true, probabilities, 0.10)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "top_decile_lift": float(top_decile["lift"]),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _evaluate_feature_set(
    feature_set: str,
    X: pd.DataFrame,
    y: pd.Series,
    ids: pd.Series,
    groups: list[str],
    config: AblationConfig,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    outer = StratifiedKFold(
        n_splits=config.outer_splits,
        shuffle=True,
        random_state=config.random_state,
    )
    probabilities = np.full(len(X), np.nan)
    predictions = np.full(len(X), -1, dtype=int)
    thresholds = np.full(len(X), np.nan)
    fold_rows = []
    prototype = _screening_pipeline(X, config)
    for fold_number, (outer_train, outer_validation) in enumerate(
        outer.split(X, y), start=1
    ):
        inner = StratifiedKFold(
            n_splits=config.inner_splits,
            shuffle=True,
            random_state=config.random_state + fold_number,
        )
        inner_probabilities = cross_val_predict(
            clone(prototype),
            X.iloc[outer_train],
            y.iloc[outer_train],
            cv=inner,
            method="predict_proba",
            n_jobs=config.n_jobs,
        )[:, 1]
        threshold, _ = select_threshold(
            y.iloc[outer_train],
            inner_probabilities,
            minimum_accuracy=config.minimum_accuracy,
        )
        fitted = clone(prototype).fit(X.iloc[outer_train], y.iloc[outer_train])
        outer_probabilities = fitted.predict_proba(X.iloc[outer_validation])[:, 1]
        outer_predictions = (outer_probabilities >= threshold).astype(int)
        probabilities[outer_validation] = outer_probabilities
        predictions[outer_validation] = outer_predictions
        thresholds[outer_validation] = threshold
        fold_metrics = _metrics_from_predictions(
            y.iloc[outer_validation].to_numpy(),
            outer_probabilities,
            outer_predictions,
        )
        fold_rows.append(
            {
                "feature_set": feature_set,
                "fold": fold_number,
                "threshold": threshold,
                "train_rows": int(len(outer_train)),
                "validation_rows": int(len(outer_validation)),
                **{
                    key: value
                    for key, value in fold_metrics.items()
                    if key != "confusion_matrix"
                },
            }
        )
    if np.isnan(probabilities).any() or np.isnan(thresholds).any() or (predictions < 0).any():
        raise AssertionError(f"{feature_set} did not produce complete OOF predictions")
    pooled = _metrics_from_predictions(y.to_numpy(), probabilities, predictions)
    result = {
        "feature_set": feature_set,
        "groups": groups,
        "feature_count": int(X.shape[1]),
        **{key: value for key, value in pooled.items() if key != "confusion_matrix"},
        "confusion_matrix": pooled["confusion_matrix"],
    }
    prediction_frame = pd.DataFrame(
        {
            "id": ids.to_numpy(),
            "actual_churn": y.to_numpy(),
            f"{feature_set}_probability": probabilities,
            f"{feature_set}_predicted": predictions,
            f"{feature_set}_threshold": thresholds,
        }
    )
    return result, prediction_frame, pd.DataFrame(fold_rows)


def choose_feature_groups(
    results: pd.DataFrame,
    config: AblationConfig,
) -> tuple[list[str], str, list[str]]:
    baseline = results.loc[results["feature_set"].eq("baseline")].iloc[0]
    individual = results.loc[results["feature_set"].str.startswith("baseline_plus_")].copy()
    individual["eligible"] = (
        individual["accuracy"].ge(config.minimum_accuracy)
        & individual["recall"].gt(baseline["recall"])
        & individual["pr_auc"].ge(baseline["pr_auc"] - config.pr_auc_tolerance)
    )
    passing_sets = individual.loc[individual["eligible"], "feature_set"].tolist()
    passing_groups = [name.removeprefix("baseline_plus_") for name in passing_sets]
    if not passing_groups:
        return [], "baseline", []
    best_row = (
        individual.loc[individual["eligible"]]
        .sort_values(["recall", "f1", "pr_auc"], ascending=False)
        .iloc[0]
    )
    return [best_row["feature_set"].removeprefix("baseline_plus_")], best_row["feature_set"], passing_groups


def run_feature_ablation(
    baseline_features: pd.DataFrame,
    candidate_groups: dict[str, pd.DataFrame],
    artifact_dir: Path,
    figure_dir: Path,
    config: AblationConfig | None = None,
) -> dict[str, object]:
    config = config or AblationConfig()
    split = split_modeling_data(baseline_features)
    test_ids = set(split.ids_test)
    development_ids = pd.concat([split.ids_train, split.ids_validation], ignore_index=True)
    if set(development_ids) & test_ids:
        raise AssertionError("Development and test customer IDs overlap")

    feature_frames = {"baseline": baseline_features}
    for group in CANDIDATE_FEATURE_GROUPS:
        feature_frames[f"baseline_plus_{group}"] = combine_candidate_groups(
            baseline_features, candidate_groups, [group]
        )

    evaluated: dict[str, dict[str, object]] = {}
    prediction_frames: dict[str, pd.DataFrame] = {}
    fold_tables = []
    for feature_set, frame in feature_frames.items():
        indexed = frame.set_index("id").loc[development_ids].reset_index()
        y = indexed["churn"].astype(int)
        ids = indexed["id"]
        X = indexed.drop(columns=["id", "churn"])
        groups = [] if feature_set == "baseline" else [feature_set.removeprefix("baseline_plus_")]
        result, predictions, folds = _evaluate_feature_set(
            feature_set, X, y, ids, groups, config
        )
        evaluated[feature_set] = result
        prediction_frames[feature_set] = predictions
        fold_tables.append(folds)

    initial_table = pd.DataFrame(
        [
            {key: value for key, value in result.items() if key not in {"groups", "confusion_matrix"}}
            for result in evaluated.values()
        ]
    )
    selected_groups, selected_set, passing_groups = choose_feature_groups(
        initial_table, config
    )

    if len(passing_groups) > 1:
        combined_name = "baseline_plus_combined"
        combined_frame = combine_candidate_groups(
            baseline_features, candidate_groups, passing_groups
        )
        indexed = combined_frame.set_index("id").loc[development_ids].reset_index()
        result, predictions, folds = _evaluate_feature_set(
            combined_name,
            indexed.drop(columns=["id", "churn"]),
            indexed["churn"].astype(int),
            indexed["id"],
            passing_groups,
            config,
        )
        evaluated[combined_name] = result
        prediction_frames[combined_name] = predictions
        fold_tables.append(folds)
        best_individual = evaluated[selected_set]
        combined_eligible = (
            result["accuracy"] >= config.minimum_accuracy
            and result["pr_auc"] >= evaluated["baseline"]["pr_auc"] - config.pr_auc_tolerance
        )
        if (
            combined_eligible
            and result["recall"] >= best_individual["recall"] + config.combined_recall_margin
        ):
            selected_groups = passing_groups
            selected_set = combined_name

    table = pd.DataFrame(
        [
            {
                **{
                    key: value
                    for key, value in result.items()
                    if key not in {"groups", "confusion_matrix"}
                },
                "selected": feature_set == selected_set,
                "groups": ",".join(result["groups"]),
            }
            for feature_set, result in evaluated.items()
        ]
    )
    baseline_row = table.loc[table["feature_set"].eq("baseline")].iloc[0]
    for metric in ["accuracy", "precision", "recall", "f1", "pr_auc", "top_decile_lift"]:
        table[f"{metric}_delta_vs_baseline"] = table[metric] - baseline_row[metric]

    merged_predictions = prediction_frames["baseline"]
    for feature_set, frame in prediction_frames.items():
        if feature_set == "baseline":
            continue
        merged_predictions = merged_predictions.merge(
            frame.drop(columns=["actual_churn"]),
            on="id",
            how="left",
            validate="one_to_one",
        )
    selected_predictions = prediction_frames[selected_set]
    baseline_predictions = prediction_frames["baseline"]
    bootstrap = paired_prediction_bootstrap_intervals(
        baseline_predictions["actual_churn"].to_numpy(),
        selected_predictions[f"{selected_set}_probability"].to_numpy(),
        selected_predictions[f"{selected_set}_predicted"].to_numpy(),
        baseline_predictions["baseline_probability"].to_numpy(),
        baseline_predictions["baseline_predicted"].to_numpy(),
        iterations=config.bootstrap_iterations,
        random_state=config.random_state,
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(artifact_dir / "feature_ablation.csv", index=False)
    pd.concat(fold_tables, ignore_index=True).to_csv(
        artifact_dir / "feature_ablation_folds.csv", index=False
    )
    merged_predictions.to_csv(
        artifact_dir / "feature_ablation_oof_predictions.csv", index=False
    )
    (artifact_dir / "feature_ablation_bootstrap.json").write_text(
        json.dumps(bootstrap, indent=2) + "\n"
    )
    selection = {
        "selection_scope": "development_nested_oof",
        "development_rows": int(len(development_ids)),
        "excluded_test_rows": int(len(test_ids)),
        "test_ids_used_for_selection": False,
        "selection_rule": {
            "minimum_accuracy": config.minimum_accuracy,
            "recall_must_exceed_baseline": True,
            "maximum_pr_auc_decline": config.pr_auc_tolerance,
            "combined_required_recall_margin": config.combined_recall_margin,
        },
        "passing_individual_groups": passing_groups,
        "selected_feature_set": selected_set,
        "selected_feature_groups": selected_groups,
        "selected_for_full_model_trial": bool(selected_groups),
    }
    (artifact_dir / "selected_feature_groups.json").write_text(
        json.dumps(selection, indent=2) + "\n"
    )
    plot_feature_ablation(table, figure_dir / "feature_ablation.png")
    return {
        "selection": selection,
        "results": table.to_dict(orient="records"),
        "bootstrap": bootstrap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", type=Path, default=Path("data/raw/client_data.csv"))
    parser.add_argument("--price", type=Path, default=Path("data/raw/price_data.csv"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--figures", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    client = pd.read_csv(args.client)
    price = pd.read_csv(args.price)
    baseline, _ = build_features(client, price, production_feature_groups=[])
    groups = build_candidate_feature_groups(client, price, baseline)
    summary = run_feature_ablation(
        baseline, groups, args.artifacts, args.figures
    )
    selection = summary["selection"]
    print(
        f"Selected feature set: {selection['selected_feature_set']} "
        f"(groups={selection['selected_feature_groups']})"
    )


if __name__ == "__main__":
    main()
