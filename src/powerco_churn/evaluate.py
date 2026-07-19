"""Evaluate the frozen selected model on the fixed historical holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from powerco_churn.analysis import (
    binned_churn_table,
    gain_lift_table,
    paired_bootstrap_intervals,
    top_fraction_summary,
)
from powerco_churn.metrics import classification_metrics
from powerco_churn.modeling import split_modeling_data
from powerco_churn.reporting import (
    business_sensitivity,
    plot_binned_churn,
    plot_confusion_comparison,
    plot_gain_lift,
    plot_metric_comparison,
    plot_permutation_importance,
    plot_precision_recall,
    plot_threshold_tradeoff,
)


def evaluate(data_path: Path, artifact_dir: Path, figure_dir: Path) -> dict[str, object]:
    frame = pd.read_csv(data_path)
    split = split_modeling_data(frame)
    bundle = joblib.load(artifact_dir / "training_bundle.joblib")
    expected_ids = bundle["split_ids"]["test"]
    if split.ids_test.tolist() != expected_ids:
        raise ValueError("Test IDs differ from the frozen training split")

    selected_name = bundle["selected_model"]
    threshold = float(bundle["selected_threshold"])
    selected_model = bundle["models"][selected_name]
    baseline_model = bundle["models"]["standard_random_forest"]
    dummy_model = bundle["models"]["dummy"]
    selected_prob = selected_model.predict_proba(split.X_test)[:, 1]
    baseline_prob = baseline_model.predict_proba(split.X_test)[:, 1]
    dummy_prob = dummy_model.predict_proba(split.X_test)[:, 1]
    y_test = split.y_test.to_numpy()

    selected_metrics = classification_metrics(y_test, selected_prob, threshold)
    baseline_metrics = classification_metrics(y_test, baseline_prob, 0.50)
    dummy_metrics = classification_metrics(y_test, dummy_prob, 0.50)
    top_10 = top_fraction_summary(y_test, selected_prob, 0.10)
    top_20 = top_fraction_summary(y_test, selected_prob, 0.20)
    enrichment = (
        selected_metrics["precision"] / selected_metrics["churn_prevalence"]
        if selected_metrics["churn_prevalence"] else None
    )
    bootstrap = paired_bootstrap_intervals(
        y_test,
        selected_prob,
        threshold,
        baseline_prob,
        baseline_threshold=0.50,
        iterations=5_000,
        random_state=42,
    )
    recall_gain = selected_metrics["recall"] - baseline_metrics["recall"]
    recall_multiple = (
        selected_metrics["recall"] / baseline_metrics["recall"]
        if baseline_metrics["recall"] else None
    )
    results = {
        "evaluation_role": "fixed_historical_holdout",
        "selected_model": selected_name,
        "selected_threshold": threshold,
        "accuracy_constraint_applied_to_validation": bundle["minimum_validation_accuracy"],
        "test_accuracy_meets_85_percent": bool(selected_metrics["accuracy"] >= 0.85),
        "test_rows": int(len(y_test)),
        "dummy_test": dummy_metrics,
        "baseline_random_forest_test": baseline_metrics,
        "selected_model_test": selected_metrics,
        "ranking": {"top_10_percent": top_10, "top_20_percent": top_20},
        "operating_precision_base_rate_enrichment": float(enrichment) if enrichment is not None else None,
        "bootstrap_intervals": bootstrap,
        "improvement": {
            "recall_percentage_point_gain": float(100 * recall_gain),
            "recall_multiple": float(recall_multiple) if recall_multiple is not None else None,
            "accuracy_percentage_point_change": float(
                100 * (selected_metrics["accuracy"] - baseline_metrics["accuracy"])
            ),
        },
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "evaluation_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    (artifact_dir / "bootstrap_intervals.json").write_text(json.dumps(bootstrap, indent=2) + "\n")

    predicted = (selected_prob >= threshold).astype(int)
    predictions = pd.DataFrame({
        "id": split.ids_test.to_numpy(),
        "actual_churn": y_test,
        "predicted_churn": predicted,
        "churn_probability": selected_prob,
        "decision_threshold": np.repeat(threshold, len(y_test)),
    })
    predictions.to_csv(artifact_dir / "test_predictions.csv", index=False)

    threshold_table = pd.DataFrame(bundle["threshold_tables"][selected_name])
    threshold_table.to_csv(artifact_dir / "validation_thresholds.csv", index=False)
    gain_table = gain_lift_table(y_test, selected_prob, groups=10)
    gain_table.to_csv(artifact_dir / "gain_lift.csv", index=False)
    bin_features = [
        "margin_net_pow_ele",
        "contract_remaining_days",
        "customer_tenure_days",
        "price_off_peak_var_dec_jan_delta",
    ]
    bin_table = binned_churn_table(split.X_train, split.y_train, bin_features, quantiles=5)
    bin_table.to_csv(artifact_dir / "bin_analysis.csv", index=False)
    plot_metric_comparison(baseline_metrics, selected_metrics, figure_dir / "model_comparison.png")
    plot_confusion_comparison(baseline_metrics, selected_metrics, figure_dir / "confusion_matrices.png")
    plot_precision_recall(y_test, baseline_prob, selected_prob, figure_dir / "precision_recall_curve.png")
    plot_threshold_tradeoff(
        threshold_table, threshold, bundle["minimum_validation_accuracy"],
        figure_dir / "threshold_tradeoff.png",
    )
    plot_gain_lift(gain_table, top_10, top_20, figure_dir / "gain_lift.png")
    plot_binned_churn(bin_table, figure_dir / "feature_bins.png")
    importance = plot_permutation_importance(
        selected_model, split.X_test, split.y_test, figure_dir / "permutation_importance.png"
    )
    importance.to_csv(artifact_dir / "permutation_importance.csv", index=False)
    scenarios = business_sensitivity(
        split.X_test, selected_prob, predicted, figure_dir / "business_sensitivity.png"
    )
    scenarios.to_csv(artifact_dir / "business_scenarios.csv", index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/modeling_data.csv"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--figures", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    results = evaluate(args.data, args.artifacts, args.figures)
    chosen = results["selected_model_test"]
    print(
        f"Historical-holdout accuracy={chosen['accuracy']:.3f}, recall={chosen['recall']:.3f}, "
        f"precision={chosen['precision']:.3f}, PR-AUC={chosen['pr_auc']:.3f}"
    )


if __name__ == "__main__":
    main()
