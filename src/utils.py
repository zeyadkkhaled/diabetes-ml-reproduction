"""
Utility functions, seed management, and exact R evaluation metrics.
Mirrors `00_packages_auxiliary_functions.R` from:
Rosińska, A., & Smaga, Ł. (2025). Application of machine learning in diabetes diagnosis.
Biometrical Letters, 62(2), 113-140.
"""

from __future__ import annotations

import os
import random
from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def set_all_seeds(seed: int = 123) -> None:
    """Fix random seeds across Python, NumPy, and hash seed for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def matthews_corrcoef_fun(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Exact translation of `matthews_corrcoef_fun` from `00_packages_auxiliary_functions.R`.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn = float(cm[0, 0])
    fp = float(cm[0, 1])
    fn = float(cm[1, 0])
    tp = float(cm[1, 1])

    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom > 0:
        return float((tp * tn - fp * fn) / denom)
    return 0.0


def evaluation_measures(
    pred_prob: np.ndarray,
    pred_class: np.ndarray,
    y_true: np.ndarray,
) -> Dict[str, Any]:
    """
    Exact translation of `evaluation_measures` from `00_packages_auxiliary_functions.R`.

    Computes:
      - confusion matrix (TP, FP, FN, TN)
      - accuracy
      - balanced_accuracy = (sensitivity + specificity) / 2
      - sensitivity (recall / TPR)
      - specificity (TNR)
      - precision (PPV)
      - npv = TN / (TN + FN)
      - f1_score = 2 * sensitivity * precision / (sensitivity + precision)
      - mcc (Matthews correlation coefficient)
      - roc_auc (area under ROC curve)
      - pr_auc (integral / trapezoidal area under Precision-Recall curve, matching PRROC::pr.curve)
    """
    y_true = np.asarray(y_true, dtype=int)
    pred_class = np.asarray(pred_class, dtype=int)
    pred_prob = np.asarray(pred_prob, dtype=float)

    cm = confusion_matrix(y_true, pred_class, labels=[0, 1])
    tn, fp, fn, tp = (
        float(cm[0, 0]),
        float(cm[0, 1]),
        float(cm[1, 0]),
        float(cm[1, 1]),
    )
    total = tn + fp + fn + tp

    accuracy = (tp + tn) / total if total > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1_score = (
        (2.0 * sensitivity * precision) / (sensitivity + precision)
        if (sensitivity + precision) > 0
        else 0.0
    )
    balanced_accuracy = (sensitivity + specificity) / 2.0
    mcc = matthews_corrcoef_fun(pred_class, y_true)
    roc_auc = float(roc_auc_score(y_true, pred_prob))

    prec_curve, rec_curve, _ = precision_recall_curve(y_true, pred_prob)
    # Sort recall ascending for trapezoidal AUC matching PRROC::pr.curve auc.integral
    order = np.argsort(rec_curve)
    pr_auc = float(auc(rec_curve[order], prec_curve[order]))

    metrics = {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "npv": npv,
        "f1_score": f1_score,
        "mcc": mcc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }
    return {
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        "metrics": metrics,
    }


METRIC_ORDER = [
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "npv",
    "f1_score",
    "mcc",
    "roc_auc",
    "pr_auc",
]


def metrics_dict_to_dataframe(results_list: list[dict]) -> pd.DataFrame:
    """Convert a list of result dicts into a clean summary DataFrame."""
    df = pd.DataFrame(results_list)
    return df
