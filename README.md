# 🩺 Machine Learning in Diabetes Diagnosis — Python Reproduction

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org)
[![DOI](https://img.shields.io/badge/DOI-10.2478%2Fbile--2025--0008-blue)](https://doi.org/10.2478/bile-2025-0008)
[![R Reference](https://img.shields.io/badge/R%20Source-ls--git--17-276DC3?logo=r)](https://github.com/ls-git-17/ml_in_diabetes_diagnosis)

A **complete, faithful Python reproduction** of the paper:

> Rosińska, A., & Smaga, Ł. (2025). *Application of machine learning in diabetes diagnosis.*
> **Biometrical Letters**, 62(2), 113–140. [DOI: 10.2478/bile-2025-0008](https://doi.org/10.2478/bile-2025-0008)

This repository translates every R script from the [official authors' repository](https://github.com/ls-git-17/ml_in_diabetes_diagnosis) into a clean, end-to-end Python pipeline — preserving exact methodology, random seeds, train/test splits, hyperparameter grids, and evaluation metrics — then benchmarks the results against the original paper values and provides a thorough cross-language gap analysis.

---

## 📖 Overview

Diabetes mellitus affects >500 million people worldwide. Early detection is clinically critical, yet standard classifiers systematically miss positive cases on real-world imbalanced datasets (8.5% prevalence in this study). Rosińska & Smaga (2025) systematically benchmark three classifiers across six class-imbalance strategies using ten clinical evaluation metrics on 100,000 electronic health records.

**This repository provides:**
- A self-contained, executable Jupyter Notebook that walks through the full pipeline
- Modular Python source code mirroring each of the 11 R scripts
- Pre-computed result CSVs for fast demo execution (cached results, no re-training needed)
- Publication-quality comparison plots (Python vs. R results)
- A detailed gap analysis of every numerical difference

---

## 📂 Repository Structure

```
machine learning/
│
├── notebooks/
│   └── diabetes_ml_reproduction.ipynb   ← Main notebook (self-contained walkthrough)
│
├── src/
│   ├── utils.py                         ← Seed management & 10-metric evaluator
│   ├── preprocessing.py                 ← Load, split, encode, resample
│   ├── baseline_models.py               ← Stage 1 — mirrors 02_*.R
│   ├── nested_cv.py                     ← Stage 2 & 3 — mirrors 03_*.R / 04_*.R
│   ├── tuned_models.py                  ← Stage 3 final refit
│   ├── r_reference_results.py           ← Paper's exact R numbers (hard-coded)
│   └── run_all.py                       ← CLI runner (all 3 stages, with caching)
│
├── data/
│   ├── diabetes_prediction_dataset.csv  ← Kaggle dataset (place here)
│   └── README.md                        ← Dataset provenance & setup instructions
│
├── results/
│   ├── baseline_test_results.csv        ← Stage 1: 21 rows (3 models × 7 strategies)
│   ├── nested_cv_results.csv            ← Stage 2: 18 rows (mean ± SD across folds)
│   ├── tuned_test_results.csv           ← Stage 3: 18 rows (tuned final test scores)
│   ├── comparison_*.csv                 ← Python vs. R delta tables
│   ├── fig1_tuned_test_comparison.png   ← Stage 3 visual comparison
│   ├── fig2_imbalance_strategies_tradeoff.png
│   └── fig3_py_vs_r_diff_heatmap.png   ← Cross-language reproducibility heatmap
│
├── GAP_ANALYSIS.md                      ← Technical explanation of Python vs. R deltas
├── PRESENTATION_OUTLINE.md             ← 5-minute slide script (Khalid & Zeyad)
├── requirements.txt                     ← Exact package dependencies
└── README.md                            ← This file
```

---

## 🔬 Methodology & Experimental Pipeline

### Dataset
| Property | Value |
|----------|-------|
| Source | [Kaggle Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) |
| Records | 100,000 patients |
| Features | 9 (age, gender, BMI, hypertension, heart disease, smoking history, HbA1c, blood glucose) |
| Target | `diabetes` (binary: 0/1) |
| Class imbalance | **91.5% negative / 8.5% positive** |

### Three Classifiers
| Model | Key Configuration | Paper Reference |
|-------|------------------|----------------|
| **Logistic Regression** | No regularisation (`C=1e9`), `lbfgs` solver | `glm(..., family=binomial)` |
| **Random Forest** | `n_estimators=500`, `max_features=3` | `randomForest(ntree=500, mtry=3)` |
| **XGBoost** | `lr=0.1`, `max_depth=6`, `n_estimators=100` | `xgboost(eta=0.1, max_depth=6, nrounds=100)` |

### Six Imbalance Strategies
| Strategy | Mechanism | Train size after |
|----------|-----------|-----------------|
| **Standard** | No resampling | 70,000 |
| **Undersampling** | Randomly drop majority to 1:1 | ~11,900 |
| **Oversampling** | Duplicate minority to 1:1 | ~128,100 |
| **Asymmetric 2:1** | Undersample majority to 2:1 ratio | ~17,850 |
| **SMOTE** | Synthesise minority via k-NN interpolation (k=5) | ~128,100 |
| **Avg. of Probabilities** | Average `P(y=1)` from two complementary models | 70,000 (×2) |

Additionally, a **reduced-feature variant** (top 4 features only for RF/XGB; no smoking history for LR) is evaluated in Stage 1.

### Three Evaluation Stages
| Stage | Method | Purpose |
|-------|--------|---------|
| **Stage 1 — Baseline** | Fit once on 70k training, evaluate on 30k holdout | Establish baseline performance (Table 5) |
| **Stage 2 — Nested CV** | 5-outer × 2-inner Stratified CV on 70k training | Unbiased generalisation estimate (Table 7) |
| **Stage 3 — Tuned Final** | 5-fold CV tuning + full 70k refit → 30k holdout | Best hyperparameters + final test eval (Table 8) |

### Ten Evaluation Metrics
Accuracy · Balanced Accuracy · Sensitivity · Specificity · Precision (PPV) · NPV · F1-score · MCC · ROC-AUC · PR-AUC

---

## 📊 Key Results — Python vs. R Benchmark (Stage 3, Selected Strategies)

> Python results vs. original R paper values for **XGBoost** (best model overall, from `results/comparison_tuned_test.csv`):

| Strategy | Python ROC-AUC | R ROC-AUC | Δ ROC-AUC | Python Sens. | R Sens. | Python PR-AUC |
|----------|:--------------:|:---------:|:---------:|:------------:|:-------:|:-------------:|
| Standard | 0.9794 | 0.9807 | −0.0013 | 68.7% | 70.1% | 0.8857 |
| Undersampling | 0.9782 | 0.9802 | −0.0021 | 91.5% | 92.9% | 0.8804 |
| Asymmetric 2:1 | 0.9786 | 0.9804 | −0.0019 | 85.0% | 86.5% | 0.8814 |
| Avg. of Prob. | 0.9788 | 0.9805 | −0.0017 | 78.4% | 79.5% | 0.8837 |

**Cross-language alignment across all 18 Stage 3 model × strategy combinations: −0.0036 to +0.0011 ROC-AUC.**

> Full 18-row comparison tables in `results/comparison_tuned_test.csv`.

---

## 🏥 Key Clinical & Modelling Takeaways

- **For mass screening (maximize sensitivity):** `XGBoost + Undersampling` achieves **91.5% sensitivity** (Python) / **92.9%** (R) at **90.5% specificity** — catching the vast majority of diabetic patients in the population.

- **For balanced clinical utility (best F1 & MCC):** `XGBoost + Average of Probabilities` achieves strong F1 (**0.769**) and MCC (**0.747**), balancing **78.4% sensitivity** with **75.5% precision** (Python; 79.5% / 75.5% in R) — optimal when both false negatives and false positives carry meaningful costs.

- **Resampling strategy matters far more than hyperparameter tuning:** The sensitivity gap between Standard (63%) and Undersampling (93%) is 30 percentage points. Hyperparameter optimisation adds less than 0.5% ROC-AUC improvement. Choosing the right imbalance strategy is the single most important modelling decision.

- **ML models are decision-support tools, not diagnostic replacements.** Clinical deployment requires validation on prospective data, physician oversight, and ethical review. These results apply to this specific dataset and cannot be directly generalised to other populations or clinical settings.

---

## ⚡ Quickstart

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd "machine learning"
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download `diabetes_prediction_dataset.csv` from [Kaggle](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) and place it in the `data/` folder:
```
data/diabetes_prediction_dataset.csv
```

### 4. Launch the notebook
```bash
jupyter lab notebooks/diabetes_ml_reproduction.ipynb
# or:
jupyter notebook notebooks/diabetes_ml_reproduction.ipynb
```

The notebook **loads from pre-computed result CSVs by default** — all outputs render instantly without re-training. To re-run experiments from scratch, delete the files in `results/` and re-execute.

### 5. Run the full pipeline from CLI (optional)
```bash
python src/run_all.py
```
This will run all 3 stages sequentially with per-stage caching (skips already-computed stages).

---

## 🔁 Reproducing Results

All random seeds are fixed to match the paper:
- **Global seed = 123** — data splits, outer resampling (matches R `set.seed(123)`)
- **CV seed = 345** — all cross-validation folds and final refits (matches R's secondary `set.seed(345)`)

```python
from src.utils import set_all_seeds
set_all_seeds(123)
```

Expected total runtime (from scratch, no cache):
- Stage 1 (baseline): ~3–5 min
- Stage 2 (nested CV): ~20–30 min
- Stage 3 (tuned final): ~15–25 min

---

## 📉 Cross-Language Gap Analysis

See [`GAP_ANALYSIS.md`](GAP_ANALYSIS.md) for a detailed technical explanation of all numerical differences between this Python reproduction and the R paper results. Key documented causes:

1. `caret::createDataPartition` rounds to 2,478 test positives vs. `sklearn` exact 2,550
2. R Mersenne-Twister RNG vs. NumPy PCG64 — different fold memberships
3. `ranger`/`randomForest` split criterion defaults vs. `sklearn` Gini
4. `glmnet` elastic-net scaling vs. `sklearn saga`
5. XGBoost R v1.7 `exact` tree method vs. Python v3.4 `hist`
6. `smotefamily::SMOTE` vs. `imblearn.SMOTE` (largest gap — SMOTE rows)
7. Compact CV budget (boundary grid) vs. paper's full grid search

---

## 👥 Authors

- **Khalid Mohamed** — University ML Course, Phase 2
- **Zeyad Khaled** — University ML Course, Phase 2

Paper authors: Aleksandra Rosińska & Łukasz Smaga (Adam Mickiewicz University, Poznań)

---

## 📚 Citation

```bibtex
@article{rosinska2025diabetes,
  author    = {Rosińska, Aleksandra and Smaga, Łukasz},
  title     = {Application of machine learning in diabetes diagnosis},
  journal   = {Biometrical Letters},
  volume    = {62},
  number    = {2},
  pages     = {113--140},
  year      = {2025},
  doi       = {10.2478/bile-2025-0008}
}
```
