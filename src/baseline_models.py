"""
Stage 1: Baseline models on the 70/30 train/test split.
Mirrors:
  - `02_evaluation_test_set_lr.R`
  - `02_evaluation_test_set_rf.R`
  - `02_evaluation_test_set_xgboost.R`
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.preprocessing import (
    apply_resampling,
    encode_baseline_features,
    load_dataset,
    split_train_test,
)
from src.utils import evaluation_measures, set_all_seeds


STRATEGIES = [
    "standard",
    "undersampling",
    "oversampling",
    "asymmetric",
    "smote",
    "avg_probabilities",
]


def _make_baseline_model(model_name: str, seed: int = 123):
    if model_name == "lr":
        # Unregularized logistic regression mirroring R glm(..., family = binomial)
        return LogisticRegression(C=1e9, max_iter=1000, solver="lbfgs", random_state=seed)
    if model_name == "rf":
        # Mirrors randomForest(..., ntree = 500, mtry = 3)
        return RandomForestClassifier(
            n_estimators=500, max_features=3, random_state=seed, n_jobs=-1
        )
    if model_name == "xgb":
        # Mirrors xgboost(..., eta = 0.1, max_depth = 6, nrounds = 100)
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            learning_rate=0.1,
            max_depth=6,
            n_estimators=100,
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {model_name}")


def _encode_smote_02(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    In `02_evaluation_test_set_*.R`, SMOTE converts `gender` to (Female==1) and
    `smoking_history` to integer factor codes 1..6 (`as.numeric(as.factor(...))`).
    """
    tr = train_df.copy()
    te = test_df.copy()
    y_train = tr.pop("diabetes").astype(int)
    y_test = te.pop("diabetes").astype(int)

    tr["gender"] = (tr["gender"] == "Female").astype(float)
    te["gender"] = (te["gender"] == "Female").astype(float)

    levels = sorted(tr["smoking_history"].unique())
    mapping = {val: float(i + 1) for i, val in enumerate(levels)}
    tr["smoking_history"] = tr["smoking_history"].map(mapping).astype(float)
    te["smoking_history"] = te["smoking_history"].map(mapping).fillna(0.0).astype(float)
    return tr, y_train, te, y_test


def run_baseline_experiments(
    data_path: str | Path | None = None,
    seed: int = 123,
) -> pd.DataFrame:
    """Run all Stage 1 baseline experiments (LR, RF, XGBoost x 6 strategies + reduced)."""
    set_all_seeds(seed)
    df = load_dataset(data_path) if data_path else load_dataset()
    train_df, test_df = split_train_test(df, test_size=0.3, random_state=seed)

    records: List[Dict] = []

    for model_name in ["lr", "rf", "xgb"]:
        drop_first = model_name == "lr"
        X_tr, y_tr, X_te, y_te = encode_baseline_features(
            train_df, test_df, binary_gender=True, drop_first_smoking=drop_first
        )

        probs_cache: Dict[str, np.ndarray] = {}

        for strategy in ["standard", "undersampling", "oversampling", "asymmetric"]:
            set_all_seeds(seed)
            X_res, y_res = apply_resampling(X_tr, y_tr, strategy=strategy, seed=seed)
            clf = _make_baseline_model(model_name, seed=seed)
            clf.fit(X_res, y_res)
            prob = clf.predict_proba(X_te)[:, 1]
            pred = (prob > 0.5).astype(int)
            probs_cache[strategy] = prob

            res = evaluation_measures(prob, pred, y_te.values)
            records.append(
                {
                    "stage": "baseline_test",
                    "model": model_name.upper(),
                    "strategy": strategy,
                    **res["metrics"],
                    **res["confusion_matrix"],
                }
            )

        # SMOTE (dup_size = 10 in 02_*.R)
        set_all_seeds(seed)
        X_tr_sm, y_tr_sm, X_te_sm, y_te_sm = _encode_smote_02(train_df, test_df)
        X_res_sm, y_res_sm = apply_resampling(
            X_tr_sm, y_tr_sm, strategy="smote", seed=seed, smote_dup_size=10
        )
        clf_sm = _make_baseline_model(model_name, seed=seed)
        clf_sm.fit(X_res_sm, y_res_sm)
        prob_sm = clf_sm.predict_proba(X_te_sm)[:, 1]
        pred_sm = (prob_sm > 0.5).astype(int)
        res_sm = evaluation_measures(prob_sm, pred_sm, y_te_sm.values)
        records.append(
            {
                "stage": "baseline_test",
                "model": model_name.upper(),
                "strategy": "smote",
                **res_sm["metrics"],
                **res_sm["confusion_matrix"],
            }
        )

        # Average of probabilities:
        # LR averages Standard + Oversampling; RF & XGBoost average Standard + Undersampling
        partner = "oversampling" if model_name == "lr" else "undersampling"
        prob_avg = (probs_cache["standard"] + probs_cache[partner]) / 2.0
        pred_avg = (prob_avg > 0.5).astype(int)
        res_avg = evaluation_measures(prob_avg, pred_avg, y_te.values)
        records.append(
            {
                "stage": "baseline_test",
                "model": model_name.upper(),
                "strategy": "avg_probabilities",
                **res_avg["metrics"],
                **res_avg["confusion_matrix"],
            }
        )

        # Reduced / Simplified feature variants from 02_*.R
        if model_name == "lr":
            # LR without smoking_history
            cols_no_smoke = [c for c in X_tr.columns if not c.startswith("smoking_history")]
            clf_red = _make_baseline_model("lr", seed=seed)
            clf_red.fit(X_tr[cols_no_smoke], y_tr)
            prob_red = clf_red.predict_proba(X_te[cols_no_smoke])[:, 1]
        else:
            # RF & XGBoost top 4 features
            top4 = ["HbA1c_level", "blood_glucose_level", "bmi", "age"]
            clf_red = _make_baseline_model(model_name, seed=seed)
            clf_red.fit(X_tr[top4], y_tr)
            prob_red = clf_red.predict_proba(X_te[top4])[:, 1]
        pred_red = (prob_red > 0.5).astype(int)
        res_red = evaluation_measures(prob_red, pred_red, y_te.values)
        records.append(
            {
                "stage": "baseline_test",
                "model": model_name.upper(),
                "strategy": "reduced_features",
                **res_red["metrics"],
                **res_red["confusion_matrix"],
            }
        )

    return pd.DataFrame(records)


if __name__ == "__main__":
    df_res = run_baseline_experiments()
    print(df_res[["model", "strategy", "accuracy", "balanced_accuracy", "sensitivity", "f1_score", "mcc", "roc_auc", "pr_auc"]].to_string(index=False))
