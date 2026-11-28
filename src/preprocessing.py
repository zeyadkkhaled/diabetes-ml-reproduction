"""
Data loading, preliminary analysis, train/test splitting, encoding, and resampling.
Mirrors `01_preliminary_analysis.R` and the preprocessing/resampling steps in
`02_*.R`, `03_*.R`, and `04_*.R`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split


DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "diabetes_prediction_dataset.csv"


def load_dataset(path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw Kaggle diabetes prediction dataset (100,000 rows, 9 columns)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Please place 'diabetes_prediction_dataset.csv' in data/."
        )
    return pd.read_csv(path)


def preliminary_summary(df: pd.DataFrame) -> dict:
    """
    Compute descriptive statistics mirroring `01_preliminary_analysis.R`:
    class proportions, gender proportions, medians by diabetes status, etc.
    """
    summary = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "diabetes_counts": df["diabetes"].value_counts().to_dict(),
        "diabetes_prop": df["diabetes"].value_counts(normalize=True).to_dict(),
        "median_age_no_diabetes": float(df.loc[df["diabetes"] == 0, "age"].median()),
        "median_age_diabetes": float(df.loc[df["diabetes"] == 1, "age"].median()),
        "median_bmi_no_diabetes": float(df.loc[df["diabetes"] == 0, "bmi"].median()),
        "median_bmi_diabetes": float(df.loc[df["diabetes"] == 1, "bmi"].median()),
        "median_hba1c_no_diabetes": float(df.loc[df["diabetes"] == 0, "HbA1c_level"].median()),
        "median_hba1c_diabetes": float(df.loc[df["diabetes"] == 1, "HbA1c_level"].median()),
        "median_glucose_no_diabetes": float(df.loc[df["diabetes"] == 0, "blood_glucose_level"].median()),
        "median_glucose_diabetes": float(df.loc[df["diabetes"] == 1, "blood_glucose_level"].median()),
    }
    return summary


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.3,
    random_state: int = 123,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stratified 70/30 train/test split mirroring `caret::createDataPartition(data$diabetes, p = 0.7)`
    with `set.seed(123)`.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["diabetes"],
        random_state=random_state,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def encode_baseline_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    binary_gender: bool = True,
    drop_first_smoking: bool = False,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Encode features mirroring `02_evaluation_test_set_*.R`:
    - `gender`: `ifelse(gender == "Female", 1, 0)` when `binary_gender=True`.
    - `smoking_history`: one-hot encoded (mirrors R `model.matrix(~ smoking_history - 1)` or `glm` factor dummies).
    """
    tr = train_df.copy()
    te = test_df.copy()

    y_train = tr.pop("diabetes").astype(int)
    y_test = te.pop("diabetes").astype(int)

    if binary_gender:
        tr["gender"] = (tr["gender"] == "Female").astype(int)
        te["gender"] = (te["gender"] == "Female").astype(int)
        cat_cols = ["smoking_history"]
    else:
        cat_cols = ["gender", "smoking_history"]

    tr_enc = pd.get_dummies(tr, columns=cat_cols, drop_first=drop_first_smoking, dtype=float)
    te_enc = pd.get_dummies(te, columns=cat_cols, drop_first=drop_first_smoking, dtype=float)
    te_enc = te_enc.reindex(columns=tr_enc.columns, fill_value=0.0)
    return tr_enc, y_train, te_enc, y_test


def encode_tidymodels_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Encode features mirroring `recipes::step_dummy(all_nominal_predictors())` in `03_*.R` and `04_*.R`:
    drops first alphabetical level of `gender` ('Female') and `smoking_history` ('No Info').
    """
    tr = train_df.copy()
    te = test_df.copy()

    y_train = tr.pop("diabetes").astype(int)
    y_test = te.pop("diabetes").astype(int)

    tr_enc = pd.get_dummies(tr, columns=["gender", "smoking_history"], drop_first=True, dtype=float)
    te_enc = pd.get_dummies(te, columns=["gender", "smoking_history"], drop_first=True, dtype=float)
    te_enc = te_enc.reindex(columns=tr_enc.columns, fill_value=0.0)
    return tr_enc, y_train, te_enc, y_test


def apply_resampling(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    strategy: str,
    seed: int = 123,
    smote_dup_size: int | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply one of the paper's resampling strategies to training data ONLY:
      - 'standard': no resampling
      - 'undersampling': 1:1 random majority undersampling
      - 'oversampling': 1:1 random minority oversampling with replacement
      - 'asymmetric': 2:1 majority-to-minority random undersampling
      - 'smote': SMOTE (K=5)
    """
    rng = np.random.RandomState(seed)
    X_arr = X_train.copy()
    y_arr = y_train.copy()

    if strategy == "standard":
        return X_arr, y_arr

    idx_0 = np.where(y_arr.values == 0)[0]
    idx_1 = np.where(y_arr.values == 1)[0]

    if strategy == "undersampling":
        chosen_0 = rng.choice(idx_0, size=len(idx_1), replace=False)
        idx = np.concatenate([chosen_0, idx_1])
        return X_arr.iloc[idx].reset_index(drop=True), y_arr.iloc[idx].reset_index(drop=True)

    if strategy == "oversampling":
        chosen_1 = rng.choice(idx_1, size=len(idx_0), replace=True)
        idx = np.concatenate([idx_0, chosen_1])
        return X_arr.iloc[idx].reset_index(drop=True), y_arr.iloc[idx].reset_index(drop=True)

    if strategy == "asymmetric":
        target_0 = min(2 * len(idx_1), len(idx_0))
        chosen_0 = rng.choice(idx_0, size=target_0, replace=False)
        idx = np.concatenate([chosen_0, idx_1])
        return X_arr.iloc[idx].reset_index(drop=True), y_arr.iloc[idx].reset_index(drop=True)

    if strategy == "smote":
        if smote_dup_size is not None:
            # Mirrors smotefamily::SMOTE(..., K=5, dup_size=10) in 02_*.R
            n_target_1 = len(idx_1) * (smote_dup_size + 1)
            sampling_strategy = {1: min(n_target_1, len(idx_0))}
        else:
            # Mirrors themis::step_smote(diabetes) default 1:1 ratio in 03_*.R & 04_*.R
            sampling_strategy = "auto"
        sm = SMOTE(k_neighbors=5, sampling_strategy=sampling_strategy, random_state=seed)
        X_res, y_res = sm.fit_resample(X_arr, y_arr)
        return pd.DataFrame(X_res, columns=X_arr.columns), pd.Series(y_res, name=y_arr.name)

    raise ValueError(f"Unknown resampling strategy: {strategy}")
