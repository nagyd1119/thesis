from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score
)
import numpy as np

def compute_metrics(y_true, y_pred, y_proba):
    return {
        "f1_minority": f1_score(y_true, y_pred, pos_label=1),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def best_f1_threshold(y_true, y_proba, steps=200):
    thresholds = np.linspace(0.01, 0.99, steps)
    best_f1 = -1.0
    best_t = 0.5

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_true, y_pred, pos_label=1)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t

    return best_f1, best_t