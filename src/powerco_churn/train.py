"""Train candidate churn models and select a validation-only decision threshold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from powerco_churn.metrics import classification_metrics
from powerco_churn.modeling import (
    fit_candidates,
    select_candidate,
    select_threshold,
    split_modeling_data,
)


def train_models(data_path: Path, artifact_dir: Path, minimum_accuracy: float = 0.85) -> dict[str, object]:
    frame = pd.read_csv(data_path)
    split = split_modeling_data(frame)
    models, search_details = fit_candidates(split.X_train, split.y_train)

    validation: dict[str, dict[str, object]] = {}
    threshold_tables: dict[str, list[dict[str, float]]] = {}
    for name, model in models.items():
        probabilities = model.predict_proba(split.X_validation)[:, 1]
        if name == "dummy":
            threshold = 0.50
            threshold_tables[name] = []
        else:
            threshold, table = select_threshold(split.y_validation, probabilities, minimum_accuracy)
            threshold_tables[name] = table
        validation[name] = classification_metrics(split.y_validation.to_numpy(), probabilities, threshold)
        validation[name]["fixed_0_50"] = classification_metrics(
            split.y_validation.to_numpy(), probabilities, 0.50
        )

    eligible_names = [
        "standard_random_forest",
        "class_weighted_random_forest",
        "balanced_random_forest",
        "xgboost",
    ]
    selected_name = select_candidate(validation, eligible_names)
    selected_threshold = float(validation[selected_name]["threshold"])

    artifact_dir.mkdir(parents=True, exist_ok=True)
    split_ids = {
        "train": split.ids_train.tolist(),
        "validation": split.ids_validation.tolist(),
        "test": split.ids_test.tolist(),
    }
    summary = {
        "selection_rule": "maximum validation recall with accuracy >= 0.85; ties: F1, precision, threshold",
        "minimum_validation_accuracy": minimum_accuracy,
        "selected_model": selected_name,
        "selected_threshold": selected_threshold,
        "split_rows": {key: len(value) for key, value in split_ids.items()},
        "validation_metrics": validation,
        "search": search_details,
    }
    bundle = {
        "models": models,
        "selected_model": selected_name,
        "selected_threshold": selected_threshold,
        "minimum_validation_accuracy": minimum_accuracy,
        "split_ids": split_ids,
        "threshold_tables": threshold_tables,
    }
    joblib.dump(bundle, artifact_dir / "training_bundle.joblib")
    (artifact_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.DataFrame(threshold_tables[selected_name]).to_csv(artifact_dir / "validation_thresholds.csv", index=False)
    comparison = pd.DataFrame([
        {
            "model": name,
            "selected": name == selected_name,
            "threshold": metrics["threshold"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "pr_auc": metrics["pr_auc"],
            "roc_auc": metrics["roc_auc"],
            "specificity": metrics["specificity"],
            "top_decile_lift": metrics["top_decile_lift"],
            "cv_average_precision": search_details[name]["cv_average_precision"],
        }
        for name, metrics in validation.items()
    ])
    comparison.to_csv(artifact_dir / "validation_model_comparison.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/modeling_data.csv"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--minimum-accuracy", type=float, default=0.85)
    args = parser.parse_args()
    summary = train_models(args.data, args.artifacts, args.minimum_accuracy)
    selected = summary["selected_model"]
    metrics = summary["validation_metrics"][selected]
    print(
        f"Selected {selected} at threshold {metrics['threshold']:.2f}: "
        f"validation accuracy={metrics['accuracy']:.3f}, recall={metrics['recall']:.3f}"
    )


if __name__ == "__main__":
    main()
