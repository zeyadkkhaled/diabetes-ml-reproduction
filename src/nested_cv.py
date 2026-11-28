"""
Stage 2: Stratified Nested Cross-Validation (5 outer x 3 inner folds) on the 70,000-row train set.
Mirrors:
  - `03_evaluation_sncv_lr.R`
  - `03_evaluation_sncv_rf.R`
  - `03_evaluation_sncv_xgboost.R`
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Dict, List, Tuple

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.preprocessing import (
    apply_resampling,
    encode_tidymodels_features,
    load_dataset,
    split_train_test,
)
from src.utils import METRIC_ORDER, evaluation_measures, set_all_seeds


def get_param_grid(model_name: str, n_features: int, fast_cv: bool = True) -> List[Dict]:
    """Return hyperparameter grids matching tidymodels `grid_regular(...)` in `03_*.R` & `04_*.R`.
    When `fast_cv=True`, uses a compact boundary grid (9 LR, 9 RF, 16 XGB configs) for laptop-scale execution.
    """
    if model_name == "lr":
        levels = 3 if fast_cv else 4
        penalties = np.logspace(-10, 0, levels)
        mixtures = np.linspace(0.0, 1.0, levels)
        return [
            {"C": float(1.0 / max(p * 70000, 1e-12)), "penalty_val": float(p), "l1_ratio": float(m)}
            for p, m in itertools.product(penalties, mixtures)
        ]
    if model_name == "rf":
        mtrys = [2, 3, 4]
        min_leaves = [1, 5, 10]
        return [
            {"max_features": m, "min_samples_leaf": ml}
            for m, ml in itertools.product(mtrys, min_leaves)
        ]
    if model_name == "xgb":
        if fast_cv:
            min_ns = [5, 20]
            depths = [3, 7]
            lrs = [0.01, 0.1]
            mtrys = [2, 4]
        else:
            min_ns = [5, 12, 20]
            depths = [3, 5, 7]
            lrs = list(np.logspace(-2, -1, 3))
            mtrys = [2, 3, 4]
        return [
            {
                "min_child_weight": mn,
                "max_depth": d,
                "learning_rate": float(lr),
                "colsample_bytree": float(m / n_features),
                "mtry": m,
            }
            for mn, d, lr, m in itertools.product(min_ns, depths, lrs, mtrys)
        ]
    raise ValueError(f"Unknown model: {model_name}")


def fit_predict_model(
    model_name: str,
    params: Dict,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    seed: int = 345,
    n_jobs: int = -1,
    n_estimators_override: int | None = None,
) -> np.ndarray:
    """Fit a single model configuration and return positive-class probabilities."""
    if model_name == "lr":
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)
        clf = LogisticRegression(
            C=params["C"],
            l1_ratio=params["l1_ratio"],
            solver="saga",
            max_iter=200,
            tol=1e-3,
            random_state=seed,
        )
        clf.fit(X_tr_s, y_tr)
        return clf.predict_proba(X_val_s)[:, 1]

    n_trees = n_estimators_override if n_estimators_override is not None else 1000

    if model_name == "rf":
        clf = RandomForestClassifier(
            n_estimators=n_trees,
            max_features=params["max_features"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=seed,
            n_jobs=n_jobs,
        )
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_val)[:, 1]

    if model_name == "xgb":
        clf = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=n_trees,
            min_child_weight=params["min_child_weight"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            colsample_bytree=params["colsample_bytree"],
            tree_method="hist",
            random_state=seed,
            n_jobs=n_jobs,
        )
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_val)[:, 1]

    raise ValueError(f"Unknown model: {model_name}")


def tune_on_cv(
    model_name: str,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    strategy: str,
    n_splits: int = 2,
    cv_seed: int = 345,
    cv_n_estimators: int = 200,
    fast_cv: bool = True,
) -> Tuple[Dict, float]:
    """
    Perform Stratified K-Fold CV with resampling inside each fold,
    selecting the best hyperparameters by mean ROC-AUC.
    """
    grid = get_param_grid(model_name, X_tr.shape[1], fast_cv=fast_cv)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
    folds = list(skf.split(X_tr, y_tr))

    # Precompute resampled training folds once per strategy so grid search doesn't repeat resampling
    resampled_folds = []
    for fold_idx, (tr_idx, val_idx) in enumerate(folds):
        X_f_tr = X_tr.iloc[tr_idx].reset_index(drop=True)
        y_f_tr = y_tr.iloc[tr_idx].reset_index(drop=True)
        X_f_val = X_tr.iloc[val_idx].reset_index(drop=True)
        y_f_val = y_tr.iloc[val_idx].reset_index(drop=True)
        X_f_res, y_f_res = apply_resampling(
            X_f_tr, y_f_tr, strategy=strategy, seed=cv_seed + fold_idx
        )
        resampled_folds.append((X_f_res, y_f_res, X_f_val, y_f_val))

    best_auc = -1.0
    best_params = grid[0]
    for params in grid:
        aucs = []
        for X_f_res, y_f_res, X_f_val, y_f_val in resampled_folds:
            prob = fit_predict_model(
                model_name,
                params,
                X_f_res,
                y_f_res,
                X_f_val,
                seed=cv_seed,
                n_jobs=-1,
                n_estimators_override=cv_n_estimators,
            )
            aucs.append(roc_auc_score(y_f_val, prob))
        mean_auc = float(np.mean(aucs))
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_params = params

    return best_params, best_auc


def run_nested_cv_experiments(
    data_path: str | Path | None = None,
    seed: int = 123,
    models: List[str] | None = None,
) -> pd.DataFrame:
    """
    Run 5-outer x 3-inner Stratified Nested CV on the 70,000-row training set
    for LR, RF, and XGBoost across all 6 strategies.
    """
    set_all_seeds(seed)
    df = load_dataset(data_path) if data_path else load_dataset()
    train_df, test_df = split_train_test(df, test_size=0.3, random_state=seed)
    X_train, y_train, _, _ = encode_tidymodels_features(train_df, test_df)

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    outer_folds = list(outer_cv.split(X_train, y_train))

    models = models or ["lr", "rf", "xgb"]
    records: List[Dict] = []

    for model_name in models:
        outer_probs: Dict[str, List[np.ndarray]] = {
            s: [] for s in ["standard", "undersampling", "oversampling", "asymmetric", "smote"]
        }
        outer_y_trues: List[np.ndarray] = []

        for outer_idx, (tr_idx, val_idx) in enumerate(outer_folds):
            print(f"    [Nested CV] {model_name.upper()} outer fold {outer_idx + 1}/5...", flush=True)
            X_out_tr = X_train.iloc[tr_idx].reset_index(drop=True)
            y_out_tr = y_train.iloc[tr_idx].reset_index(drop=True)
            X_out_val = X_train.iloc[val_idx].reset_index(drop=True)
            y_out_val = y_train.iloc[val_idx].reset_index(drop=True)
            outer_y_trues.append(y_out_val.values)

            for strategy in ["standard", "undersampling", "oversampling", "asymmetric", "smote"]:
                print(f"      - tuning {strategy}...", flush=True)
                best_params, _ = tune_on_cv(
                    model_name, X_out_tr, y_out_tr, strategy=strategy, n_splits=2, cv_seed=345, cv_n_estimators=200
                )
                X_res, y_res = apply_resampling(
                    X_out_tr, y_out_tr, strategy=strategy, seed=345 + outer_idx
                )
                prob = fit_predict_model(
                    model_name, best_params, X_res, y_res, X_out_val, seed=345, n_estimators_override=500
                )
                outer_probs[strategy].append(prob)

        # Aggregate mean & sd across 5 outer folds for the 5 resampling strategies
        for strategy in ["standard", "undersampling", "oversampling", "asymmetric", "smote"]:
            fold_metrics = []
            for fold_idx in range(5):
                prob = outer_probs[strategy][fold_idx]
                pred = (prob > 0.5).astype(int)
                res = evaluation_measures(prob, pred, outer_y_trues[fold_idx])
                fold_metrics.append(res["metrics"])
            df_m = pd.DataFrame(fold_metrics)
            row = {"stage": "nested_cv", "model": model_name.upper(), "strategy": strategy}
            for m in METRIC_ORDER:
                row[f"{m}_mean"] = float(df_m[m].mean())
                row[f"{m}_sd"] = float(df_m[m].std(ddof=1))
            records.append(row)

        # Average of probabilities (LR: Standard+OS; RF/XGB: Standard+US)
        partner = "oversampling" if model_name == "lr" else "undersampling"
        fold_metrics_avg = []
        for fold_idx in range(5):
            prob_avg = (outer_probs["standard"][fold_idx] + outer_probs[partner][fold_idx]) / 2.0
            pred_avg = (prob_avg > 0.5).astype(int)
            res = evaluation_measures(prob_avg, pred_avg, outer_y_trues[fold_idx])
            fold_metrics_avg.append(res["metrics"])
        df_m_avg = pd.DataFrame(fold_metrics_avg)
        row_avg = {
            "stage": "nested_cv",
            "model": model_name.upper(),
            "strategy": "avg_probabilities",
        }
        for m in METRIC_ORDER:
            row_avg[f"{m}_mean"] = float(df_m_avg[m].mean())
            row_avg[f"{m}_sd"] = float(df_m_avg[m].std(ddof=1))
        records.append(row_avg)

    return pd.DataFrame(records)


if __name__ == "__main__":
    df_res = run_nested_cv_experiments()
    print(df_res[["model", "strategy", "accuracy_mean", "balanced_accuracy_mean", "sensitivity_mean", "f1_score_mean", "mcc_mean", "roc_auc_mean", "pr_auc_mean"]].to_string(index=False))
