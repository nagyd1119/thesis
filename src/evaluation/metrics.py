from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
)
import numpy as np


def compute_metrics(y_true, y_pred, y_proba):

    return {
        "f1_minority":       f1_score(y_true, y_pred, pos_label=1),
        "roc_auc":           roc_auc_score(y_true, y_proba),
        "pr_auc":            average_precision_score(y_true, y_proba),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def best_f1_threshold(y_true, y_proba, steps=200):

    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)

    thresholds = np.linspace(0.01, 0.99, steps)

    preds = (y_proba[:, None] >= thresholds).astype(np.int8)

    pos_mask = (y_true == 1)
    neg_mask = ~pos_mask

    tp = preds[pos_mask].sum(axis=0).astype(np.float64)
    fp = preds[neg_mask].sum(axis=0).astype(np.float64)
    fn = (1 - preds[pos_mask]).sum(axis=0).astype(np.float64)

    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0, 2.0 * tp / denom, 0.0)

    best_idx = int(np.argmax(f1s))
    return float(f1s[best_idx]), float(thresholds[best_idx])