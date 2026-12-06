"""
Feature Importance and Explainability Module for AI Customer Churn Predictor.

Extracts model-specific feature importances (tree-based importances and Logistic
Regression absolute/signed coefficients), computes optional SHAP explanations,
generates top-10 feature importance visualizations, and separates predictive
association from causal claims.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")

SHAP_AVAILABLE = importlib.util.find_spec("shap") is not None


def extract_feature_importance(
    model: Any,
    model_name: str,
    feature_names: List[str],
    top_n: int = 10,
) -> Tuple[pd.DataFrame, str]:
    """
    Extract feature importance scores for the given trained model.

    Supports:
        - Random Forest, Decision Tree, Gradient Boosting, XGBoost (feature_importances_)
        - Logistic Regression (coefficients and absolute magnitude)
    """
    n_features = len(feature_names)
    if n_features == 0:
        raise ValueError("Feature names list is empty.")

    if hasattr(model, "feature_importances_"):
        raw_scores = np.asarray(model.feature_importances_, dtype=float)
        if len(raw_scores) != n_features:
            raise ValueError("Mismatch between model feature_importances_ length and feature_names.")
        df = pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance": raw_scores,
                "Direction": "Non-linear Split Importance",
            }
        ).sort_values(by="Importance", ascending=False)
        method_desc = f"{model_name} impurity/gain-based feature importance (higher means stronger predictive contribution)."

    elif hasattr(model, "coef_"):
        coefs = np.asarray(model.coef_, dtype=float).ravel()
        if len(coefs) != n_features:
            raise ValueError("Mismatch between model coef_ length and feature_names.")
        df = pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance": np.abs(coefs),
                "Signed Coefficient": coefs,
                "Direction": np.where(coefs >= 0, "Increases Churn Risk (+)", "Decreases Churn Risk (-)"),
            }
        ).sort_values(by="Importance", ascending=False)
        method_desc = (
            "Logistic Regression standardized coefficient magnitude (|coef|); "
            "positive values indicate higher predicted churn log-odds, negative values indicate retention."
        )
    else:
        raise ValueError(f"Model '{model_name}' does not expose feature_importances_ or coef_.")

    total = df["Importance"].sum()
    df["Relative Share (%)"] = np.round((df["Importance"] / total) * 100, 2) if total > 0 else 0.0
    df = df.reset_index(drop=True)
    return df.head(top_n), method_desc


def compute_shap_summary(
    model: Any,
    model_name: str,
    X_sample: np.ndarray,
    feature_names: List[str],
    max_samples: int = 200,
) -> Optional[pd.DataFrame]:
    """
    Compute mean absolute SHAP values for global model explainability when SHAP is available.
    Returns None gracefully if SHAP is unsupported for the estimator or encounters an error.
    """
    if not SHAP_AVAILABLE:
        return None

    try:
        import shap

        X_sub = X_sample[: min(len(X_sample), max_samples)]
        if hasattr(model, "feature_importances_") and model_name in {
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting",
            "XGBoost",
        }:
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_sub)
        elif hasattr(model, "coef_"):
            explainer = shap.LinearExplainer(model, X_sub)
            shap_vals = explainer.shap_values(X_sub)
        else:
            return None

        # Handle binary classification outputs that return [class0, class1] or 3D (n, f, 2)
        if isinstance(shap_vals, list):
            arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0], dtype=float)
        else:
            arr = np.asarray(shap_vals, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, 1]

        mean_abs = np.mean(np.abs(arr), axis=0)
        shap_df = (
            pd.DataFrame({"Feature": feature_names, "Mean |SHAP|": np.round(mean_abs, 5)})
            .sort_values(by="Mean |SHAP|", ascending=False)
            .reset_index(drop=True)
        )
        return shap_df.head(10)
    except Exception:
        return None


def explain_top_features(importance_df: pd.DataFrame, model_name: str) -> List[str]:
    """
    Generate plain-English insights for top churn predictors, explicitly distinguishing
    predictive feature importance from causal proof.
    """
    if importance_df.empty:
        return ["No feature importance scores are available."]

    insights: List[str] = []
    top_rows = importance_df.head(5)
    for idx, row in top_rows.iterrows():
        feat = row["Feature"]
        share = row["Relative Share (%)"]
        direction = row.get("Direction", "")
        if "Signed Coefficient" in row:
            insights.append(
                f"#{idx + 1} `{feat}` contributes {share:.1f}% of total coefficient weight ({direction})."
            )
        else:
            insights.append(
                f"#{idx + 1} `{feat}` accounts for {share:.1f}% of {model_name}'s total predictive split importance."
            )

    insights.append(
        "Important Note: Feature importance measures how strongly a feature helps the model "
        "predict churn patterns in historical data. It shows predictive association rather than "
        "guaranteed causation; domain review and controlled retention experiments confirm causality."
    )
    return insights


def plot_feature_importance(
    importance_df: pd.DataFrame,
    model_name: str,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot a horizontal bar chart of the top 10 most important churn features."""
    plot_df = importance_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.2))

    colors = sns.color_palette("mako", n_colors=len(plot_df))
    bars = ax.barh(plot_df["Feature"], plot_df["Importance"], color=colors)
    ax.set_title(f"Top {len(plot_df)} Important Features - {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, share in zip(bars, plot_df["Relative Share (%)"]):
        width = bar.get_width()
        ax.text(
            width + (plot_df["Importance"].max() * 0.015 if plot_df["Importance"].max() > 0 else 0.01),
            bar.get_y() + bar.get_height() / 2,
            f"{share:.1f}%",
            va="center",
            fontsize=8.5,
        )

    ax.set_xlim(0, plot_df["Importance"].max() * 1.18 if plot_df["Importance"].max() > 0 else 1.0)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig
