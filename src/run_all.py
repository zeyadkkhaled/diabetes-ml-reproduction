"""
End-to-end Phase 2 runner: executes all stages, saves CSV/JSON results,
builds comparison tables against the R/paper results, and generates high-res plots.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.baseline_models import run_baseline_experiments
from src.nested_cv import run_nested_cv_experiments
from src.preprocessing import load_dataset, preliminary_summary
from src.r_reference_results import (
    get_r_baseline_test_results,
    get_r_nested_cv_results,
    get_r_tuned_test_results,
)
from src.tuned_models import run_tuned_experiments
from src.utils import METRIC_ORDER


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def build_comparison_table(py_df: pd.DataFrame, r_df: pd.DataFrame, is_cv: bool = False) -> pd.DataFrame:
    """Merge Python and R results and compute exact deltas (Python - R)."""
    merged = py_df.merge(r_df, on=["model", "strategy"], suffixes=("_py", "_r"))
    for m in METRIC_ORDER:
        py_col = f"{m}_mean" if is_cv else f"{m}_py"
        r_col = f"{m}_r" if f"{m}_r" in merged.columns else m
        if py_col in merged.columns and r_col in merged.columns:
            merged[f"{m}_diff"] = merged[py_col] - merged[r_col]
    return merged


def generate_plots(
    comp_base: pd.DataFrame,
    comp_cv: pd.DataFrame,
    comp_tuned: pd.DataFrame,
) -> None:
    """Generate high-resolution comparison figures in `results/`."""
    sns.set_theme(style="whitegrid", context="talk")
    strategy_order = ["standard", "undersampling", "oversampling", "asymmetric", "smote", "avg_probabilities"]
    strategy_labels = {
        "standard": "Standard",
        "undersampling": "Undersampling (1:1)",
        "oversampling": "Oversampling (1:1)",
        "asymmetric": "Asymmetric (2:1)",
        "smote": "SMOTE",
        "avg_probabilities": "Avg Probabilities",
    }

    # 1. Tuned Test Set Comparison: Python vs R across key metrics
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    key_metrics = [
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
        ("balanced_accuracy", "Balanced Accuracy"),
        ("mcc", "Matthews Correlation Coefficient (MCC)"),
    ]
    for ax, (m, title) in zip(axes.flat, key_metrics):
        df_plot = comp_tuned.copy()
        df_plot["label"] = df_plot["model"] + " | " + df_plot["strategy"].map(strategy_labels)
        x = np.arange(len(df_plot))
        w = 0.38
        ax.bar(x - w / 2, df_plot[f"{m}_py"], width=w, label="Python (Reproduced)", color="#2563eb")
        ax.bar(x + w / 2, df_plot[f"{m}_r"], width=w, label="R (Original Paper)", color="#f97316", alpha=0.85)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(df_plot["label"], rotation=60, ha="right", fontsize=8)
        ax.set_ylim(max(0.0, df_plot[[f"{m}_py", f"{m}_r"]].min().min() - 0.05), 1.02)
        ax.legend(fontsize=9)
    plt.suptitle("Stage 3 (Tuned Models on Test Set): Python vs. R Paper Results", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig1_tuned_test_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Sensitivity vs Precision Trade-off across Imbalance Strategies (Tuned Test Set)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), sharey=True)
    for ax, model in zip(axes, ["LR", "RF", "XGB"]):
        sub = comp_tuned[comp_tuned["model"] == model].set_index("strategy").reindex(strategy_order)
        x = np.arange(len(strategy_order))
        w = 0.25
        ax.bar(x - w, sub["sensitivity_py"], width=w, label="Sensitivity (Py)", color="#16a34a")
        ax.bar(x, sub["precision_py"], width=w, label="Precision (Py)", color="#2563eb")
        ax.bar(x + w, sub["f1_score_py"], width=w, label="F1-Score (Py)", color="#9333ea")
        ax.set_title(f"{model} — Imbalance Strategies", fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([strategy_labels[s] for s in strategy_order], rotation=35, ha="right", fontsize=9)
        ax.set_ylim(0, 1.05)
        if model == "LR":
            ax.legend(fontsize=9, loc="lower left")
    plt.suptitle("Class Imbalance Handling Trade-off: Sensitivity vs. Precision & F1 (Tuned Test Set)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig2_imbalance_strategies_tradeoff.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Heatmap of Absolute Differences |Python - R| across Stage 2 (Nested CV) & Stage 3 (Tuned Test)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    metrics_hm = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1_score", "mcc", "roc_auc", "pr_auc"]
    for ax, (comp_df, title) in zip(
        axes,
        [(comp_cv, "Stage 2: Stratified Nested CV |Py - R|"), (comp_tuned, "Stage 3: Tuned Test Set |Py - R|")],
    ):
        diff_mat = comp_df[[f"{m}_diff" for m in metrics_hm]].abs().copy()
        diff_mat.columns = metrics_hm
        diff_mat.index = comp_df["model"] + " | " + comp_df["strategy"].map(strategy_labels)
        sns.heatmap(diff_mat, annot=True, fmt=".4f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "|Python - R|"}, annot_kws={"size": 8})
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.tick_params(axis="x", rotation=35, labelsize=9)
        ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig3_py_vs_r_diff_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[1/4] Running preliminary dataset summary...")
    summary_path = RESULTS_DIR / "preliminary_summary.json"
    if not summary_path.exists():
        df = load_dataset()
        summary = preliminary_summary(df)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print("[2/4] Stage 1: Baseline models on test set...")
    base_path = RESULTS_DIR / "baseline_test_results.csv"
    if base_path.exists():
        print("      Loaded cached baseline_test_results.csv")
        base_df = pd.read_csv(base_path)
    else:
        t1 = time.time()
        base_df = run_baseline_experiments()
        base_df.to_csv(base_path, index=False)
        print(f"      Done in {time.time() - t1:.1f}s")

    print("[3/4] Running Stage 3: Final 5-CV Tuning & Test Evaluation...")
    tuned_path = RESULTS_DIR / "tuned_test_results.csv"
    if tuned_path.exists():
        print("      Loaded cached tuned_test_results.csv")
        tuned_df = pd.read_csv(tuned_path)
    else:
        t3 = time.time()
        tuned_parts = []
        for m in ["lr", "rf", "xgb"]:
            part_path = RESULTS_DIR / f"tuned_test_{m}.csv"
            if part_path.exists():
                print(f"      Loaded cached tuned_test_{m}.csv")
                tuned_parts.append(pd.read_csv(part_path))
            else:
                df_m = run_tuned_experiments(models=[m])
                df_m.to_csv(part_path, index=False)
                tuned_parts.append(df_m)
        tuned_df = pd.concat(tuned_parts, ignore_index=True)
        tuned_df.to_csv(tuned_path, index=False)
        print(f"      Done in {time.time() - t3:.1f}s")

    print("[4/4] Running Stage 2: Stratified Nested CV (5x3)...")
    cv_path = RESULTS_DIR / "nested_cv_results.csv"
    if cv_path.exists():
        print("      Loaded cached nested_cv_results.csv")
        cv_df = pd.read_csv(cv_path)
    else:
        t2 = time.time()
        cv_parts = []
        for m in ["lr", "rf", "xgb"]:
            part_path = RESULTS_DIR / f"nested_cv_{m}.csv"
            if part_path.exists():
                print(f"      Loaded cached nested_cv_{m}.csv")
                cv_parts.append(pd.read_csv(part_path))
            else:
                df_m = run_nested_cv_experiments(models=[m])
                df_m.to_csv(part_path, index=False)
                cv_parts.append(df_m)
        cv_df = pd.concat(cv_parts, ignore_index=True)
        cv_df.to_csv(cv_path, index=False)
        print(f"      Done in {time.time() - t2:.1f}s")

    # Comparisons
    comp_base = build_comparison_table(base_df, get_r_baseline_test_results(), is_cv=False)
    comp_cv = build_comparison_table(cv_df, get_r_nested_cv_results(), is_cv=True)
    comp_tuned = build_comparison_table(tuned_df, get_r_tuned_test_results(), is_cv=False)

    comp_base.to_csv(RESULTS_DIR / "comparison_baseline_test.csv", index=False)
    comp_cv.to_csv(RESULTS_DIR / "comparison_nested_cv.csv", index=False)
    comp_tuned.to_csv(RESULTS_DIR / "comparison_tuned_test.csv", index=False)

    generate_plots(comp_base, comp_cv, comp_tuned)
    print(f"All Phase 2 experiments & plots completed in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
