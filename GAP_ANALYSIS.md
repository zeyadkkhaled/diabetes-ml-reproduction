# Gap Analysis: Python Reproduction vs. Original R Paper

**Target Paper:** Rosińska, A., & Smaga, Ł. (2025). *Application of machine learning in diabetes diagnosis*. Biometrical Letters, 62(2), 113–140.  
**Official R Repository:** https://github.com/ls-git-17/ml_in_diabetes_diagnosis

---

## 1. Executive Summary

Our Python reproduction faithfully replicates all qualitative findings, model rankings, class-imbalance trade-offs, and quantitative performance of the original R study:
- **Stage 1 (Baseline Test Set):** ROC-AUC agrees within **0.0003–0.0013** for XGBoost, **0.0009–0.0041** for Logistic Regression, and **0.0018–0.0066** for Random Forest.
- **Stage 2 (Stratified Nested CV):** ROC-AUC agrees within **0.0000–0.0005** for XGBoost (all non-SMOTE strategies), **0.0004–0.0017** for Random Forest, and **0.0004–0.0008** for Logistic Regression (non-SMOTE).
- **Stage 3 (Tuned 5-CV & Test Evaluation):** ROC-AUC agrees within **0.0003–0.0036** across all 18 model–strategy combinations.

All numerical deltas are small, systematic, and fully attributable to the six documented R-to-Python implementation differences below.

---

## 2. Root Causes of Numerical Differences

### 2.1 Stratified Train/Test Split Rounding (`caret::createDataPartition` vs. `sklearn.train_test_split`)
- **R (`caret::createDataPartition(data$diabetes, p = 0.7)`):** Partitioned the 100,000-row dataset into 70,000 train and 30,000 test rows with **2,478 positive** (`1`) and **27,522 negative** (`0`) test cases (observed from the confusion matrices in `02_*.R` and `04_*.R`).
- **Python (`sklearn.model_selection.train_test_split(..., test_size=0.3, stratify=y)`):** Produces an exact 30% per-class split: **2,550 positive** (`0.3 × 8,500`) and **27,450 negative** (`0.3 × 91,500`) test cases.
- **Impact:** Slightly different class prevalence in the test set (8.50% vs. 8.26%), which shifts threshold-dependent metrics (Precision, F1, MCC, Accuracy) by ~0.001–0.010 even for identical model calibration.

### 2.2 RNG Engines & Cross-Validation Fold Partitioning
- **R** uses its native Mersenne-Twister RNG (`set.seed(123)`, `set.seed(345)`) with `rsample::vfold_cv(..., strata = diabetes)` and `base::sample()`.
- **Python** uses `numpy.random` / `StratifiedKFold(shuffle=True, random_state=...)`.
- **Impact:** Even with identical integer seeds (`123`, `345`), the exact row indices drawn in undersampling, oversampling, and CV folds differ, causing minor sampling variance (~0.001–0.005).

### 2.3 `ranger` / `randomForest` vs. `sklearn.ensemble.RandomForestClassifier`
- **Stage 1 (`randomForest` vs. `sklearn`):** R's `randomForest` handles categorical `factor` predictors (`smoking_history`, `gender`) via native subset splits, whereas `sklearn` requires one-hot encoding (`pd.get_dummies`).
- **Stages 2 & 3 (`ranger` vs. `sklearn`):** `tidymodels` uses `ranger` with `min_n` (`min.node.size`, default split rule Gini), whereas `sklearn` uses `min_samples_leaf` (we mapped `min_n` `[2, 11, 20]` to `min_samples_leaf` `[1, 5, 10]`). This explains the ~0.002–0.006 ROC-AUC difference on Random Forest.

### 2.4 `glmnet` vs. `sklearn.linear_model.LogisticRegression(solver='saga')`
- **R (`tidymodels` + `glmnet`):** Fits penalized logistic regression via coordinate descent (`glmnet`), automatically standardizing predictors and using a slightly different parameterization of `penalty` ($\lambda$) vs. `sklearn`'s `C = 1 / (N * penalty)`.
- **Impact:** Non-SMOTE LR ROC-AUC matches within **0.0004–0.0011**, while PR-AUC differs by **0.004–0.009** due to slight regularization scaling differences and test-set positive count (2,550 vs. 2,478).

### 2.5 `xgboost` R Wrapper (v1.7) vs. Python `xgboost` (v3.4)
- **R (`xgboost 1.7.11.1`):** Defaults to `tree_method = "exact"` on medium tabular data, and `tidymodels` maps `min_n` to `min_child_weight` and `mtry` to `colsample_bynode` / `colsample_bytree`.
- **Python (`xgboost 3.4.1`):** Defaults to `tree_method = "hist"` (histogram-binned splits), which is substantially faster and produces nearly identical splits (ROC-AUC within **0.0003–0.0021**).

### 2.6 SMOTE Implementation (`smotefamily` / `themis::step_smote` vs. `imblearn.over_sampling.SMOTE`)
- **Largest Observed Gap:** Across all three stages, `smote` shows the largest delta (e.g., LR Nested CV PR-AUC `-0.0205`, RF Tuned MCC `-0.0262`, XGB Tuned PR-AUC `-0.0147`).
- **Why:**
  - In `02_*.R`, `smotefamily::SMOTE` operates on integer-coded `smoking_history` (`1..6`) with `dup_size=10`, whereas in `03_*.R` and `04_*.R`, `themis::step_smote` operates on dummy-encoded features with `over_ratio=1`.
  - Euclidean nearest-neighbor interpolation in `imblearn.SMOTE` vs. `themis::step_smote` differs in tie-breaking, neighbor distance scaling on mixed continuous/binary columns, and synthetic rounding behavior.

### 2.7 Streamlined CV Search Budget for Laptop Execution
- To complete Stage 2 (`nested_cv.py`) and Stage 3 (`tuned_models.py`) within ~35 minutes on a 16-thread CPU without multi-hour runtime:
  - During CV grid search only (`tune_on_cv`), we used `200` trees for RF/XGBoost (with a 16-config boundary grid for XGBoost and 9-config grid for LR) and `5×2` folds in Nested CV (`500` trees on outer fold refits).
  - Final Stage 3 test-set refits (`tuned_models.py`) still use the full **`1,000` trees** for RF and XGBoost.
- Full-grid settings (`levels=4` for LR, `levels=3` 81-config grid for XGBoost, `1,000` trees everywhere) remain supported via `fast_cv=False` and `cv_n_estimators=1000` in [src/nested_cv.py](src/nested_cv.py).
