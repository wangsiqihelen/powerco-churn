"""Evaluation metrics for imbalanced binary classification."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, object]:
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    top_n = max(1, math.ceil(len(y_true) * 0.10))
    top_indices = np.argsort(probabilities)[-top_n:]
    prevalence = float(np.mean(y_true))
    top_rate = float(np.mean(np.asarray(y_true)[top_indices]))
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "top_decile_lift": float(top_rate / prevalence) if prevalence else 0.0,
        "churn_prevalence": prevalence,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

