# Phase 2 Presentation Outline (5 Minutes Strict)

**Paper:** *"Application of machine learning in diabetes diagnosis"* — Aleksandra Rosińska & Łukasz Smaga (*Biometrical Letters*, Vol. 62, No. 2, pp. 113–140, 2025).  
**Team Members:** Khalid Mohamed & Zeyad Khaled  
**Total Time:** 5:00 minutes (2:30 per speaker, alternating cleanly across 4 slides).

---

## Slide 1: Problem, Dataset & Paper Method Recap (1:00 min)
**Speaker:** **Khalid Mohamed** (0:00 – 1:00)

### Talking Points
- **Clinical & ML Problem:** Early, non-invasive screening of diabetes using routine clinical and demographic indicators. The core statistical challenge is **severe class imbalance** (only 8.5% positive cases), where standard accuracy is misleading and minority-class recall (Sensitivity) suffers.
- **Dataset:** Kaggle Diabetes Prediction Dataset (`diabetes_prediction_dataset.csv`) — **100,000 records, 9 features** (`gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level`, target `diabetes`: 91,500 negative vs. 8,500 positive).
- **Paper's Methodology (3 Models × 6 Imbalance Strategies × 3 Evaluation Stages):**
  - **Models:** Logistic Regression (LR / `glmnet`), Random Forest (RF / `ranger` & `randomForest`), and XGBoost (`xgboost`).
  - **6 Class-Imbalance Strategies:** Standard (no resampling), Undersampling (1:1), Oversampling (1:1), Asymmetric Undersampling (2:1), SMOTE (`K=5`), and Average of Probabilities (ensemble of Standard + Undersampled for RF/XGB, or Standard + Oversampled for LR).
  - **3 Evaluation Stages:** (1) Baseline 70/30 test split, (2) 5×3 Stratified Nested CV on the 70,000-row training set, and (3) 5-fold Stratified CV tuning + final test evaluation.

---

## Slide 2: Implementation Walkthrough — R to Python Translation & Exact Settings (1:30 min)
**Speaker:** **Zeyad Khaled** (1:00 – 2:30)

### Talking Points
- **Faithful Phase 2 Translation (Zero Phase 3 Additions):** Translated all 11 official R scripts (`00_*` through `04_*`) into a modular Python package (`src/utils.py`, `src/preprocessing.py`, `src/baseline_models.py`, `src/nested_cv.py`, `src/tuned_models.py`).
- **Exact Reproducibility Controls:**
  - **Fixed Seeds:** `seed=123` for stratified 70/30 split, resampling, and outer CV; `seed=345` for inner CV and hyperparameter tuning.
  - **Leakage-Free Resampling:** Undersampling, oversampling, asymmetric 2:1, and SMOTE are applied **strictly inside** each training fold — never on validation or test sets.
  - **Exact Metric Parity:** Translated `00_packages_auxiliary_functions.R` line-by-line (all 10 metrics: Accuracy, Balanced Accuracy, Sensitivity, Specificity, Precision, NPV, F1, MCC, ROC-AUC, and trapezoidal PR-AUC).
  - **Exact Hyperparameter Grids:** `glmnet` 4×4 regularization grid (`penalty` $\times$ `mixture`), `ranger` 3×3 grid (`mtry` $\times$ `min_n`, 1,000 trees), and `xgboost` 3⁴ = 81-config grid (`min_child_weight`, `max_depth`, `learning_rate`, `colsample_bytree`, 1,000 trees), tuned by `roc_auc`.
- **Live Demo Cue:** Show `notebooks/Phase2_Reproduction_Walkthrough.ipynb` running end-to-end with saved outputs.

---

## Slide 3: Results Comparison — Tables & Plots vs. Paper (1:30 min)
**Speaker:** **Khalid Mohamed** (2:30 – 4:00)

### Talking Points
- **Walk through `fig1_tuned_test_comparison.png` & `comparison_tuned_test.csv`:**
  - Highlight how closely Python reproduces the paper's ranking and absolute values across all 10 metrics (e.g., XGBoost leads in ROC-AUC ~0.980 and PR-AUC ~0.890; LR, RF, and XGBoost match R within ~0.001–0.005 on ROC-AUC/PR-AUC).
- **Walk through `fig2_imbalance_strategies_tradeoff.png`:**
  - **Standard models** achieve high Accuracy (~97.3%) and Precision (>95%), but low Sensitivity (~63–70%).
  - **Undersampling & Oversampling (1:1)** boost Sensitivity above ~88–93% and Balanced Accuracy above ~91%, at the cost of Precision (~42–47%).
  - **Average of Probabilities & Asymmetric (2:1)** strike the paper's key clinical balance — preserving high Specificity (~95–98%) and strong F1/MCC (~0.75–0.77) while lifting Sensitivity to ~78–86%.

---

## Slide 4: Gap Analysis & Q&A Readiness (1:00 min)
**Speaker:** **Zeyad Khaled** (4:00 – 5:00)

### Talking Points
- **Why Small Numerical Differences Exist (`fig3_py_vs_r_diff_heatmap.png` & `GAP_ANALYSIS.md`):**
  1. **Stratified Split Rounding:** R's `caret::createDataPartition` yields 2,478 positive test cases vs. `scikit-learn`'s `train_test_split(stratify=y)` yielding exactly 2,550 (exact 30% of 8,500).
  2. **RNG & Fold Partitioning:** R's Mersenne-Twister + `rsample::vfold_cv` vs. Python's `StratifiedKFold` produce different fold memberships and bootstrap/resampling draws.
  3. **Library Implementations:** R's `ranger` (`min.node.size`) vs. `sklearn.ensemble.RandomForestClassifier` (`min_samples_leaf`), `glmnet` coordinate descent vs. `sklearn` `saga`, and R `xgboost` 1.7 vs. Python `xgboost` 3.4 default `hist` tree builder.
- **Conclusion & Phase 3 Readiness:** The paper's findings and rankings are **fully reproduced**, giving us a verified baseline for Phase 3 enhancements (LightGBM, SHAP explainability, threshold tuning, and duplicate/feature analysis).

---

## Q&A Cheat Sheet (Both Members)
- *Q: Did you remove duplicates?* **A:** No — Phase 2 strictly follows the R scripts, which keep all 100,000 rows. Duplicate handling is reserved for Phase 3 if explored.
- *Q: Why is SMOTE included in Phase 2?* **A:** Because the original R repository (`02_*`, `03_*`, `04_*`) explicitly evaluates SMOTE as one of its 6 balancing strategies.
- *Q: Why does "Average of Probabilities" use Oversampling for LR but Undersampling for RF/XGB?* **A:** Directly verified in the R scripts (`02/03/04_*_lr.R` vs. `*_rf.R` and `*_xgboost.R`) — we matched this exact asymmetry.
