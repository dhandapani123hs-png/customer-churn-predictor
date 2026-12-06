"""
Model Evaluation Module for AI Customer Churn Predictor.

Computes classification metrics (Accuracy, Precision, Recall, F1-score, ROC-AUC),
confusion matrices, ROC curves, best-model selection, and saves comparison charts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")


def _get_positive_probabilities(model: Any, X_test: np.ndarray) -> np.ndarray:
    """Return predicted probability for positive class (churn=1)."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            return probs[:, 1]
        return probs.ravel()
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        return 1.0 / (1.0 + np.exp(-scores))
    return model.predict(X_test).astype(float)


def evaluate_models(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """
    Evaluate all trained models on the unseen test split.

    Returns a dictionary containing:
        - comparison_df: DataFrame sorted by ROC-AUC, Recall, F1-score.
        - model_details: Per-model confusion matrices, ROC curve arrays, and predictions.
        - best_model_name: Name of the top-performing model.
        - selection_reason: Human-readable explanation of why the best model won.
    """
    rows = []
    model_details: Dict[str, Dict[str, Any]] = {}
    y_true = np.asarray(y_test, dtype=int)

    for model_name, model in models.items():
        y_pred = np.asarray(model.predict(X_test), dtype=int)
        y_prob = _get_positive_probabilities(model, X_test)

        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        if len(np.unique(y_true)) >= 2:
            roc_auc = float(roc_auc_score(y_true, y_prob))
            fpr, tpr, _ = roc_curve(y_true, y_prob)
        else:
            roc_auc = 0.0
            fpr, tpr = np.array([0.0, 1.0]), np.array([0.0, 1.0])

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

        rows.append(
            {
                "Model": model_name,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-score": round(f1, 4),
                "ROC-AUC": round(roc_auc, 4),
            }
        )

        model_details[model_name] = {
            "confusion_matrix": cm,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "fpr": fpr,
            "tpr": tpr,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "metrics": {
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1-score": f1,
                "ROC-AUC": roc_auc,
            },
        }

    comparison_df = pd.DataFrame(rows).sort_values(
        by=["ROC-AUC", "Recall", "F1-score"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    best_row = comparison_df.iloc[0]
    best_model_name = str(best_row["Model"])
    selection_reason = (
        f"{best_model_name} achieved the highest ROC-AUC ({best_row['ROC-AUC']:.4f}) "
        f"with Recall={best_row['Recall']:.4f} and F1-score={best_row['F1-score']:.4f} "
        f"on the held-out stratified test set."
    )

    return {
        "comparison_df": comparison_df,
        "model_details": model_details,
        "best_model_name": best_model_name,
        "selection_reason": selection_reason,
    }


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Create a grouped bar chart comparing Accuracy, Precision, Recall, F1-score, and ROC-AUC."""
    melted = comparison_df.melt(
        id_vars=["Model"],
        value_vars=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(10, 5.2))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="viridis", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title("Model Performance Comparison on Test Set", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    plt.xticks(rotation=15, ha="right")
    ax.legend(loc="lower right", ncol=3, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_precision_recall_comparison(
    comparison_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Create a focused bar chart comparing Precision, Recall, and F1-score across models."""
    melted = comparison_df.melt(
        id_vars=["Model"],
        value_vars=["Precision", "Recall", "F1-score"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title("Precision, Recall & F1-Score Comparison (Churn Detection)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    plt.xticks(rotation=15, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot a labeled confusion matrix heatmap with TN/FP/FN/TP counts."""
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    labels = np.array(
        [
            [f"TN\n{cm[0, 0]}", f"FP\n{cm[0, 1]}"],
            [f"FN\n{cm[1, 0]}", f"TP\n{cm[1, 1]}"],
        ]
    )
    sns.heatmap(
        cm,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Retained (0)", "Churned (1)"],
        yticklabels=["Actual Retained (0)", "Actual Churned (1)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_roc_curves(
    evaluation_results: Dict[str, Any],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot ROC curves for all evaluated models on the same axes."""
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    comparison_df = evaluation_results["comparison_df"]
    details = evaluation_results["model_details"]

    for _, row in comparison_df.iterrows():
        name = row["Model"]
        auc_val = row["ROC-AUC"]
        d = details[name]
        ax.plot(d["fpr"], d["tpr"], linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline (AUC = 0.5000)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.03])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curve Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.35, linestyle="--")
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig
