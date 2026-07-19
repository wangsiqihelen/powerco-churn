"""Business ranking, uncertainty, and binned relationship analysis."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

BOOTSTRAP_METRICS = ("accuracy", "precision", "recall", "f1", "pr_auc", "top_20_capture")


def _ranked_indices(probabilities: np.ndarray) -> np.ndarray:
    """Sort descending with deterministic original-order tie handling."""
    return np.argsort(-np.asarray(probabilities), kind="stable")


def top_fraction_summary(
    y_true: np.ndarray, probabilities: np.ndarray, fraction: float
) -> dict[str, float | int]:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    y = np.asarray(y_true)
    count = max(1, int(np.ceil(len(y) * fraction)))
    top = _ranked_indices(probabilities)[:count]
    positives = int(y.sum())
    captured = int(y[top].sum())
    prevalence = float(y.mean())
    response_rate = float(y[top].mean())
    return {
        "requested_fraction": float(fraction),
        "customers": count,
        "actual_population_fraction": float(count / len(y)),
        "churners_captured": captured,
        "capture_rate": float(captured / positives) if positives else 0.0,
        "response_rate": response_rate,
        "lift": float(response_rate / prevalence) if prevalence else 0.0,
    }


def gain_lift_table(
    y_true: np.ndarray, probabilities: np.ndarray, groups: int = 10
) -> pd.DataFrame:
    if groups < 1:
        raise ValueError("groups must be positive")
    y = np.asarray(y_true)
    order = _ranked_indices(probabilities)
    chunks = np.array_split(order, min(groups, len(order)))
    total_churners = int(y.sum())
    prevalence = float(y.mean())
    rows = []
    cumulative_customers = 0
    cumulative_churners = 0
    for group_number, indices in enumerate(chunks, start=1):
        customers = len(indices)
        churners = int(y[indices].sum())
        cumulative_customers += customers
        cumulative_churners += churners
        response_rate = float(churners / customers) if customers else 0.0
        population_fraction = cumulative_customers / len(y)
        capture = cumulative_churners / total_churners if total_churners else 0.0
        rows.append({
            "risk_group": group_number,
            "customers": customers,
            "churners": churners,
            "response_rate": response_rate,
            "group_lift": float(response_rate / prevalence) if prevalence else 0.0,
            "cumulative_customers": cumulative_customers,
            "cumulative_churners": cumulative_churners,
            "cumulative_population_fraction": float(population_fraction),
            "cumulative_capture": float(capture),
            "cumulative_lift": float(capture / population_fraction) if population_fraction else 0.0,
        })
    return pd.DataFrame(rows)


def _metric_values(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predicted = (probabilities >= threshold).astype(int)
    return _metric_values_from_predictions(y_true, probabilities, predicted)


def _metric_values_from_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "top_20_capture": float(top_fraction_summary(y_true, probabilities, 0.20)["capture_rate"]),
    }


def paired_bootstrap_intervals(
    y_true: np.ndarray,
    selected_probabilities: np.ndarray,
    selected_threshold: float,
    baseline_probabilities: np.ndarray,
    baseline_threshold: float = 0.50,
    iterations: int = 5_000,
    random_state: int = 42,
) -> dict[str, object]:
    """Percentile intervals using aligned observation resamples for both models."""
    y = np.asarray(y_true)
    selected_probabilities = np.asarray(selected_probabilities)
    baseline_probabilities = np.asarray(baseline_probabilities)
    if not (len(y) == len(selected_probabilities) == len(baseline_probabilities)):
        raise ValueError("Targets and both probability arrays must have equal length")
    rng = np.random.default_rng(random_state)
    selected_samples = {metric: [] for metric in BOOTSTRAP_METRICS}
    difference_samples = {metric: [] for metric in BOOTSTRAP_METRICS}
    valid = 0
    for _ in range(iterations):
        indices = rng.integers(0, len(y), len(y))
        sample_y = y[indices]
        if np.unique(sample_y).size < 2:
            continue
        selected = _metric_values(sample_y, selected_probabilities[indices], selected_threshold)
        baseline = _metric_values(sample_y, baseline_probabilities[indices], baseline_threshold)
        valid += 1
        for metric in BOOTSTRAP_METRICS:
            selected_samples[metric].append(selected[metric])
            difference_samples[metric].append(selected[metric] - baseline[metric])

    if valid == 0:
        raise ValueError("No valid two-class bootstrap samples were produced")
    selected_point = _metric_values(y, selected_probabilities, selected_threshold)
    baseline_point = _metric_values(y, baseline_probabilities, baseline_threshold)

    def summarize(samples: dict[str, list[float]], points: dict[str, float]) -> dict[str, dict[str, float]]:
        return {
            metric: {
                "point_estimate": float(points[metric]),
                "lower_95": float(np.quantile(samples[metric], 0.025)),
                "upper_95": float(np.quantile(samples[metric], 0.975)),
            }
            for metric in BOOTSTRAP_METRICS
        }

    differences = {
        metric: selected_point[metric] - baseline_point[metric] for metric in BOOTSTRAP_METRICS
    }
    return {
        "method": "paired observation-level percentile bootstrap on frozen test predictions",
        "interpretation": (
            "Intervals quantify test-customer sampling uncertainty for fixed models; "
            "they do not include model-training variability."
        ),
        "random_state": random_state,
        "requested_iterations": iterations,
        "valid_iterations": valid,
        "selected_model": summarize(selected_samples, selected_point),
        "difference_vs_baseline": summarize(difference_samples, differences),
    }


def paired_prediction_bootstrap_intervals(
    y_true: np.ndarray,
    selected_probabilities: np.ndarray,
    selected_predictions: np.ndarray,
    baseline_probabilities: np.ndarray,
    baseline_predictions: np.ndarray,
    iterations: int = 5_000,
    random_state: int = 42,
) -> dict[str, object]:
    """Paired bootstrap for OOF predictions produced with fold-specific thresholds."""
    arrays = [
        np.asarray(y_true),
        np.asarray(selected_probabilities),
        np.asarray(selected_predictions),
        np.asarray(baseline_probabilities),
        np.asarray(baseline_predictions),
    ]
    if len({len(values) for values in arrays}) != 1:
        raise ValueError("Targets, probabilities, and predictions must have equal length")
    y, selected_prob, selected_pred, baseline_prob, baseline_pred = arrays
    rng = np.random.default_rng(random_state)
    selected_samples = {metric: [] for metric in BOOTSTRAP_METRICS}
    difference_samples = {metric: [] for metric in BOOTSTRAP_METRICS}
    valid = 0
    for _ in range(iterations):
        indices = rng.integers(0, len(y), len(y))
        sample_y = y[indices]
        if np.unique(sample_y).size < 2:
            continue
        selected = _metric_values_from_predictions(
            sample_y, selected_prob[indices], selected_pred[indices]
        )
        baseline = _metric_values_from_predictions(
            sample_y, baseline_prob[indices], baseline_pred[indices]
        )
        valid += 1
        for metric in BOOTSTRAP_METRICS:
            selected_samples[metric].append(selected[metric])
            difference_samples[metric].append(selected[metric] - baseline[metric])
    if valid == 0:
        raise ValueError("No valid two-class bootstrap samples were produced")
    selected_point = _metric_values_from_predictions(y, selected_prob, selected_pred)
    baseline_point = _metric_values_from_predictions(y, baseline_prob, baseline_pred)
    differences = {
        metric: selected_point[metric] - baseline_point[metric]
        for metric in BOOTSTRAP_METRICS
    }

    def summarize(
        samples: dict[str, list[float]], points: dict[str, float]
    ) -> dict[str, dict[str, float]]:
        return {
            metric: {
                "point_estimate": float(points[metric]),
                "lower_95": float(np.quantile(samples[metric], 0.025)),
                "upper_95": float(np.quantile(samples[metric], 0.975)),
            }
            for metric in BOOTSTRAP_METRICS
        }

    return {
        "method": "paired observation-level percentile bootstrap on nested OOF predictions",
        "interpretation": (
            "Intervals describe development-sample uncertainty after feature-set selection; "
            "they are descriptive and do not include a second independent selection sample."
        ),
        "random_state": random_state,
        "requested_iterations": iterations,
        "valid_iterations": valid,
        "selected_feature_set": summarize(selected_samples, selected_point),
        "difference_vs_baseline": summarize(difference_samples, differences),
    }


def _wilson_interval(successes: int, count: int, z: float = 1.96) -> tuple[float, float]:
    if count == 0:
        return 0.0, 0.0
    rate = successes / count
    denominator = 1 + z**2 / count
    center = (rate + z**2 / (2 * count)) / denominator
    margin = z * np.sqrt(rate * (1 - rate) / count + z**2 / (4 * count**2)) / denominator
    return float(max(0, center - margin)), float(min(1, center + margin))


def _format_bound(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:,.0f}"
    if abs(value) >= 1:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.3g}"


def _interval_label(interval: pd.Interval, number: int) -> str:
    return f"Q{number}: {_format_bound(interval.left)}–{_format_bound(interval.right)}"


def binned_churn_table(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    features: Sequence[str],
    quantiles: int = 5,
) -> pd.DataFrame:
    """Describe training-only churn rates by quantile with missing values isolated."""
    y = np.asarray(y_train)
    rows = []
    for feature in features:
        if feature not in X_train:
            raise ValueError(f"Unknown feature: {feature}")
        values = pd.to_numeric(X_train[feature], errors="coerce").reset_index(drop=True)
        nonmissing = values.notna()
        labels = pd.Series(index=values.index, dtype="object")
        order: list[str] = []
        if values[nonmissing].nunique() < 2:
            labels.loc[nonmissing] = "All observed"
            order.append("All observed")
        else:
            cut = pd.qcut(values[nonmissing], q=quantiles, duplicates="drop")
            category_labels = [
                _interval_label(interval, number)
                for number, interval in enumerate(cut.cat.categories, start=1)
            ]
            mapping = dict(zip(cut.cat.categories, category_labels, strict=True))
            labels.loc[nonmissing] = cut.astype(object).map(mapping).to_numpy()
            order.extend(category_labels)
        if (~nonmissing).any():
            labels.loc[~nonmissing] = "Missing"
            order.append("Missing")
        for bin_order, label in enumerate(order, start=1):
            mask = labels.eq(label).to_numpy()
            count = int(mask.sum())
            churners = int(y[mask].sum())
            lower, upper = _wilson_interval(churners, count)
            rows.append({
                "feature": feature,
                "bin_order": bin_order,
                "bin_label": label,
                "customers": count,
                "churners": churners,
                "churn_rate": float(churners / count) if count else 0.0,
                "lower_95": lower,
                "upper_95": upper,
            })
    return pd.DataFrame(rows)
