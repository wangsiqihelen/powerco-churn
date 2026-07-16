import numpy as np
from powerco_churn.metrics import classification_metrics


def test_metrics_include_confusion_specificity_and_lift():
    result = classification_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9]), 0.5)
    assert result["accuracy"] == 1.0
    assert result["specificity"] == 1.0
    assert result["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert result["top_decile_lift"] == 2.0

