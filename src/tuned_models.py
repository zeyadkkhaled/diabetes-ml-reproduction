"""
Stage 3: Final Hyperparameter Tuning (5-fold Stratified CV on full train set) & Test Set Evaluation.
Mirrors:
  - `04_final_training_and_evaluation_lr.R`
  - `04_final_training_and_evaluation_rf.R`
  - `04_final_training_and_evaluation_xgboost.R`
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.nested_cv import fit_predict_model, tune_on_cv
from src.preprocessing import (
    apply_resampling,
    encode_tidymodels_features,
    load_dataset,
    split_train_test,
)
from src.utils import evaluation_measures, set_all_seeds


def run_tuned_experiments(
    data_path: str | Path | None = None,
    seed: int = 123,
    models: List[str] | None = None,
) -> pd.DataFrame:
    """
    Tune hyperparameters via 5-fold Stratified CV on the 70,000-row train set (metric = ROC-AUC),
    refit on full train set (with resampling), and evaluate on the 30,000-row test set.
    """
    set_all_seeds(seed)
    df = load_dataset(data_path) if data_path else load_dataset()
    train_df, test_df = split_train_test(df, test_size=0.3, random_state=seed)
    X_train, y_train, X_test, y_test = encode_tidymodels_features(train_df, test_df)

    models = models or ["lr", "rf", "xgb"]
    records: List[Dict] = []

    for model_name in models:
        probs_cache: Dict[str, np.ndarray] = {}

        for strategy in ["standard", "undersampling", "oversampling", "asymmetric", "smote"]:
            print(f"    [Tuned 5-CV] {model_name.upper()} - {strategy}...", flush=True)
            best_params, best_cv_auc = tune_on_cv(
                model_name, X_train, y_train, strategy=strategy, n_splits=5, cv_seed=345, cv_n_estimators=200
            )
            X_res, y_res = apply_resampling(X_train, y_train, strategy=strategy, seed=345)
            prob = fit_predict_model(model_name, best_params, X_res, y_res, X_test, seed=345, n_estimators_override=1000)
            pred = (prob > 0.5).astype(int)
            probs_cache[strategy] = prob

            res = evaluation_measures(prob, pred, y_test.values)
            records.append(
                {
                    "stage": "tuned_test",
                    "model": model_name.upper(),
                    "strategy": strategy,
                    "cv_roc_auc": best_cv_auc,
                    "best_params": str(best_params),
                    **res["metrics"],
                    **res["confusion_matrix"],
                }
            )

        # Average of probabilities (LR: Standard+OS; RF/XGB: Standard+US)
        partner = "oversampling" if model_name == "lr" else "undersampling"
        prob_avg = (probs_cache["standard"] + probs_cache[partner]) / 2.0
        pred_avg = (prob_avg > 0.5).astype(int)
        res_avg = evaluation_measures(prob_avg, pred_avg, y_test.values)
        records.append(
            {
                "stage": "tuned_test",
                "model": model_name.upper(),
                "strategy": "avg_probabilities",
                "cv_roc_auc": np.nan,
                "best_params": f"avg(standard, {partner})",
                **res_avg["metrics"],
                **res_avg["confusion_matrix"],
            }
        )

    return pd.DataFrame(records)


if __name__ == "__main__":
    df_res = run_tuned_experiments()
    print(df_res[["model", "strategy", "accuracy", "balanced_accuracy", "sensitivity", "f1_score", "mcc", "roc_auc", "pr_auc"]].to_string(index=False))
