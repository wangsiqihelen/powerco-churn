"""Versioned figures and business-scenario summaries for the portfolio report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import PrecisionRecallDisplay

sns.set_theme(style="whitegrid", context="talk")
COLORS = {"Baseline RF": "#667085", "Selected model": "#1570EF"}


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison(baseline: dict, selected: dict, path: Path) -> None:
    labels = ["Accuracy", "Precision", "Recall", "F1", "PR-AUC"]
    keys = ["accuracy", "precision", "recall", "f1", "pr_auc"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    width = 0.36
    ax.bar(x - width / 2, [baseline[k] for k in keys], width, label="Baseline RF", color=COLORS["Baseline RF"])
    ax.bar(x + width / 2, [selected[k] for k in keys], width, label="Selected model", color=COLORS["Selected model"])
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Fixed historical holdout performance")
    ax.legend(frameon=False)
    _save(fig, path)


def plot_confusion_comparison(baseline: dict, selected: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, title, metrics in zip(axes, ["Baseline RF", "Selected model"], [baseline, selected], strict=False):
        c = metrics["confusion_matrix"]
        matrix = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set(title=title, xlabel="Predicted", ylabel="Actual")
        ax.set_xticklabels(["Stay", "Churn"])
        ax.set_yticklabels(["Stay", "Churn"], rotation=0)
    _save(fig, path)


def plot_precision_recall(y_true, baseline_probabilities, selected_probabilities, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    PrecisionRecallDisplay.from_predictions(y_true, baseline_probabilities, name="Baseline RF", ax=ax)
    PrecisionRecallDisplay.from_predictions(y_true, selected_probabilities, name="Selected model", ax=ax)
    ax.axhline(np.mean(y_true), color="#98A2B3", linestyle="--", label="Churn prevalence")
    ax.set_title("Precision–recall curve on fixed historical holdout")
    ax.legend(frameon=False)
    _save(fig, path)


def plot_threshold_tradeoff(table: pd.DataFrame, selected_threshold: float, minimum_accuracy: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(table["threshold"], table["accuracy"], label="Accuracy", color="#667085")
    ax.plot(table["threshold"], table["recall"], label="Recall", color="#1570EF")
    ax.axhline(minimum_accuracy, linestyle="--", color="#D92D20", label=f"{minimum_accuracy:.0%} accuracy floor")
    ax.axvline(selected_threshold, linestyle=":", color="#079455", label=f"Selected threshold {selected_threshold:.2f}")
    ax.set(xlabel="Decision threshold", ylabel="Validation score", ylim=(0, 1), title="Validation-only threshold selection")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    _save(fig, path)


def plot_gain_lift(
    table: pd.DataFrame,
    top_10: dict[str, float | int],
    top_20: dict[str, float | int],
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    gains = axes[0]
    x = np.r_[0.0, table["cumulative_population_fraction"].to_numpy()]
    y = np.r_[0.0, table["cumulative_capture"].to_numpy()]
    gains.plot(x, y, marker="o", color="#1570EF", label="Selected model")
    gains.plot([0, 1], [0, 1], linestyle="--", color="#98A2B3", label="Random targeting")
    for summary, label in ((top_10, "Top 10%"), (top_20, "Top 20%")):
        gains.scatter(summary["actual_population_fraction"], summary["capture_rate"], color="#079455", zorder=5)
        gains.annotate(
            f"{label}: {summary['capture_rate']:.1%} captured",
            (summary["actual_population_fraction"], summary["capture_rate"]),
            xytext=(8, -18), textcoords="offset points", fontsize=10,
        )
    gains.set(xlabel="Customers targeted", ylabel="Churners captured", title="Cumulative gains", xlim=(0, 1), ylim=(0, 1))
    gains.legend(frameon=False)

    lift = axes[1]
    lift.bar(table["risk_group"].astype(str), table["group_lift"], color="#1570EF")
    lift.axhline(1.0, color="#D92D20", linestyle="--", label="Random baseline")
    lift.set(xlabel="Risk decile (1 = highest)", ylabel="Lift vs. churn prevalence", title="Lift by risk decile")
    lift.legend(frameon=False)
    _save(fig, path)


def plot_binned_churn(table: pd.DataFrame, path: Path) -> None:
    features = table["feature"].drop_duplicates().tolist()
    titles = {
        "margin_net_pow_ele": "Net electricity margin",
        "contract_remaining_days": "Contract remaining (days)",
        "customer_tenure_days": "Customer tenure (days)",
        "price_off_peak_var_dec_jan_delta": "Off-peak price change (Dec−Jan)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, feature in zip(axes.flat, features, strict=False):
        subset = table.loc[table["feature"].eq(feature)].sort_values("bin_order")
        x = np.arange(len(subset))
        rate = subset["churn_rate"].to_numpy()
        errors = np.vstack([rate - subset["lower_95"].to_numpy(), subset["upper_95"].to_numpy() - rate])
        ax.errorbar(x, rate, yerr=errors, fmt="o-", capsize=4, color="#1570EF")
        ax.set_xticks(x, subset["bin_label"], rotation=18, ha="right")
        ax.set(title=titles.get(feature, feature), ylabel="Training churn rate", ylim=(0, max(0.20, float(subset["upper_95"].max()) * 1.15)))
        for position, (_, row) in enumerate(subset.iterrows()):
            ax.annotate(f"n={int(row['customers'])}", (position, row["upper_95"]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
    for ax in axes.flat[len(features):]:
        ax.axis("off")
    fig.suptitle("Training-only churn rate by feature bin", y=1.02)
    _save(fig, path)


def plot_feature_ablation(table: pd.DataFrame, path: Path) -> None:
    ordered = table.sort_values("recall", ascending=False).reset_index(drop=True)
    labels = ordered["feature_set"].str.replace("baseline_plus_", "+ ", regex=False)
    x = np.arange(len(ordered))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric, title in zip(
        axes,
        ["accuracy", "recall", "pr_auc"],
        ["Nested OOF accuracy", "Nested OOF recall", "Nested OOF PR-AUC"],
        strict=True,
    ):
        colors = np.where(ordered["selected"], "#079455", "#1570EF")
        ax.bar(x, ordered[metric], color=colors)
        if metric == "accuracy":
            ax.axhline(0.85, color="#D92D20", linestyle="--", label="85% floor")
            ax.legend(frameon=False)
        ax.set_xticks(x, labels, rotation=30, ha="right")
        ax.set(title=title, ylabel=metric.replace("_", " ").title())
    _save(fig, path)


def plot_permutation_importance(model, X_test: pd.DataFrame, y_test: pd.Series, path: Path) -> pd.DataFrame:
    result = permutation_importance(
        model, X_test, y_test, scoring="average_precision", n_repeats=3, random_state=42, n_jobs=-1
    )
    importance = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ordered = importance.sort_values("importance_mean")
    ax.barh(ordered["feature"], ordered["importance_mean"], xerr=ordered["importance_std"], color="#1570EF")
    ax.set(
        xlabel="Decrease in average precision",
        title="Fixed-holdout permutation importance",
    )
    _save(fig, path)
    return importance


def business_sensitivity(
    X_test: pd.DataFrame, probabilities: np.ndarray, predicted: np.ndarray, path: Path
) -> pd.DataFrame:
    revenue = (
        X_test["forecast_cons_12m"].clip(lower=0) * X_test["forecast_price_energy_off_peak"].clip(lower=0)
        + X_test["forecast_meter_rent_12m"].clip(lower=0)
    ).to_numpy()
    targeted = predicted.astype(bool)
    rows = []
    for discount in (0.05, 0.10, 0.20):
        for effectiveness in (0.25, 0.50, 0.75, 1.00):
            incremental = (
                probabilities * effectiveness * (1 - discount) - discount * (1 - probabilities)
            ) * revenue
            rows.append({
                "discount_rate": discount,
                "retention_effectiveness": effectiveness,
                "targeted_customers": int(targeted.sum()),
                "expected_incremental_value": float(incremental[targeted].sum()),
            })
    scenarios = pd.DataFrame(rows)
    matrix = scenarios.pivot(index="retention_effectiveness", columns="discount_rate", values="expected_incremental_value")
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.heatmap(matrix, annot=True, fmt=".0f", cmap="RdYlGn", center=0, ax=ax)
    ax.set(title="Illustrative retention-offer sensitivity", xlabel="Discount rate", ylabel="Retention effectiveness")
    _save(fig, path)
    return scenarios
