"""
Churn Prediction and Risk Classification Module for AI Customer Churn Predictor.

Applies the exact preprocessing and feature engineering transformations used during
training to single-customer inputs or batch customer datasets, computes churn
probabilities, assigns customizable risk levels, and generates customer segments.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from modules.data_preprocessing import clean_dataset
from modules.feature_engineering import engineer_features
from modules.retention_recommendations import generate_customer_recommendations


class PredictionError(ValueError):
    """Raised when input validation or prediction execution fails."""


def validate_risk_thresholds(low_threshold: float, high_threshold: float) -> Tuple[float, float]:
    """Ensure low < high thresholds and both lie in (0, 1)."""
    if not (0.05 <= low_threshold < high_threshold <= 0.95):
        raise PredictionError(
            "Risk thresholds must satisfy 0.05 <= Medium Threshold < High Threshold <= 0.95."
        )
    return float(low_threshold), float(high_threshold)


def classify_risk(
    probability: float,
    low_threshold: float = 0.40,
    high_threshold: float = 0.70,
) -> str:
    """
    Classify churn probability into Low Risk, Medium Risk, or High Risk.

    Default thresholds:
        - Below 40% (< 0.40): Low Risk
        - 40% to below 70% (0.40 <= p < 0.70): Medium Risk
        - 70% and above (>= 0.70): High Risk
    """
    if probability >= high_threshold:
        return "High Risk"
    if probability >= low_threshold:
        return "Medium Risk"
    return "Low Risk"


def assign_customer_segment(row: pd.Series, churn_prob: float) -> str:
    """Assign an actionable business segment label based on tenure, spend, and churn probability."""
    tenure = row.get("tenure_months", np.nan)
    monthly = row.get("monthly_charges", np.nan)

    is_new = pd.notna(tenure) and float(tenure) <= 6
    is_high_spend = pd.notna(monthly) and float(monthly) >= 70.0

    if churn_prob >= 0.70 and is_high_spend:
        return "High-Value At-Risk"
    if churn_prob >= 0.70 and is_new:
        return "New & Vulnerable"
    if churn_prob >= 0.70:
        return "Critical Churn Risk"
    if churn_prob >= 0.40 and is_high_spend:
        return "Price-Sensitive Watchlist"
    if churn_prob >= 0.40:
        return "Moderate Watchlist"
    if is_high_spend:
        return "Loyal High-Value"
    return "Stable Core"


def _align_features_for_model(
    X_feat: pd.DataFrame,
    expected_columns: List[str],
) -> pd.DataFrame:
    """
    Align engineered feature DataFrame columns to match the training schema.
    Missing columns are added as NaN (for pipeline imputation); extra columns are dropped.
    """
    aligned = X_feat.copy()
    for col in expected_columns:
        if col not in aligned.columns:
            aligned[col] = np.nan
    return aligned[expected_columns]


def _predict_positive_proba(model: Any, X_proc: np.ndarray) -> np.ndarray:
    """Extract churn probabilities from a trained classifier."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_proc)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            return probs[:, 1]
        return probs.ravel()
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_proc)
        return 1.0 / (1.0 + np.exp(-scores))
    return model.predict(X_proc).astype(float)


def predict_batch(
    df: pd.DataFrame,
    model: Any,
    preprocessor: Any,
    expected_feature_columns: Optional[List[str]] = None,
    low_threshold: float = 0.40,
    high_threshold: float = 0.70,
    decision_threshold: float = 0.50,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Run batch churn predictions on a customer DataFrame using the fitted preprocessor and model.

    Returns:
        results_df: Customer records enriched with churn_prediction, churn_probability,
                    churn_probability_pct, risk_level, customer_segment, and top_recommendation.
        summary: Risk distribution counts, percentages, and average churn probability.
    """
    validate_risk_thresholds(low_threshold, high_threshold)
    if df is None or df.empty:
        raise PredictionError("Input customer dataset for prediction is empty.")

    # Preserve actual churn status if present for comparison on At-Risk page
    actual_churn: Optional[pd.Series] = None
    churn_cols = [c for c in df.columns if str(c).strip().lower() == "churn"]
    if churn_cols:
        actual_churn = df[churn_cols[0]].reset_index(drop=True)

    X_clean, _, customer_ids, _ = clean_dataset(df, target_col="churn", is_training=False)
    X_feat, _ = engineer_features(X_clean)

    # Determine expected columns from preprocessor if not explicitly passed
    if expected_feature_columns is None and hasattr(preprocessor, "feature_names_in_"):
        expected_feature_columns = list(preprocessor.feature_names_in_)

    if expected_feature_columns:
        X_aligned = _align_features_for_model(X_feat, expected_feature_columns)
    else:
        X_aligned = X_feat

    try:
        X_proc = preprocessor.transform(X_aligned)
        probs = _predict_positive_proba(model, X_proc)
    except Exception as exc:
        raise PredictionError(f"Failed to score customer records: {exc}") from exc

    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    pred_labels = np.where(probs >= decision_threshold, "Yes", "No")
    risk_levels = [classify_risk(float(p), low_threshold, high_threshold) for p in probs]

    results = X_clean.copy().reset_index(drop=True)
    results.insert(0, "customer_id", customer_ids.reset_index(drop=True))
    if actual_churn is not None:
        results["actual_churn"] = actual_churn

    results["churn_prediction"] = pred_labels
    results["churn_probability"] = np.round(probs, 4)
    results["churn_probability_pct"] = np.round(probs * 100.0, 1)
    results["risk_level"] = risk_levels

    segments: List[str] = []
    top_actions: List[str] = []
    for idx, row in results.iterrows():
        prob = float(row["churn_probability"])
        segments.append(assign_customer_segment(row, prob))
        recs = generate_customer_recommendations(row, churn_probability=prob)
        top_actions.append(recs[0]["action"] if recs else "Maintain standard engagement")

    results["customer_segment"] = segments
    results["recommended_action"] = top_actions

    results_sorted = results.sort_values(by="churn_probability", ascending=False).reset_index(drop=True)

    total = len(results_sorted)
    high_cnt = int((results_sorted["risk_level"] == "High Risk").sum())
    med_cnt = int((results_sorted["risk_level"] == "Medium Risk").sum())
    low_cnt = int((results_sorted["risk_level"] == "Low Risk").sum())

    summary = {
        "total_customers": total,
        "predicted_churn_count": int((results_sorted["churn_prediction"] == "Yes").sum()),
        "predicted_churn_rate_pct": round(float((results_sorted["churn_prediction"] == "Yes").mean() * 100), 2),
        "avg_churn_probability_pct": round(float(results_sorted["churn_probability_pct"].mean()), 2),
        "high_risk_count": high_cnt,
        "high_risk_pct": round((high_cnt / total) * 100, 2) if total else 0.0,
        "medium_risk_count": med_cnt,
        "medium_risk_pct": round((med_cnt / total) * 100, 2) if total else 0.0,
        "low_risk_count": low_cnt,
        "low_risk_pct": round((low_cnt / total) * 100, 2) if total else 0.0,
        "segment_counts": results_sorted["customer_segment"].value_counts().to_dict(),
    }

    return results_sorted, summary


def predict_single_customer(
    customer_data: Dict[str, Any],
    model: Any,
    preprocessor: Any,
    expected_feature_columns: Optional[List[str]] = None,
    low_threshold: float = 0.40,
    high_threshold: float = 0.70,
    decision_threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Predict churn outcome, probability, risk level, segment, and retention actions
    for a single customer dictionary.
    """
    if not customer_data:
        raise PredictionError("Customer input dictionary cannot be empty.")

    single_df = pd.DataFrame([customer_data])
    results_df, _ = predict_batch(
        single_df,
        model=model,
        preprocessor=preprocessor,
        expected_feature_columns=expected_feature_columns,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
        decision_threshold=decision_threshold,
    )

    row = results_df.iloc[0]
    prob = float(row["churn_probability"])
    recommendations = generate_customer_recommendations(row, churn_probability=prob)

    return {
        "customer_id": str(row["customer_id"]),
        "churn_prediction": str(row["churn_prediction"]),
        "churn_probability": prob,
        "churn_probability_pct": float(row["churn_probability_pct"]),
        "risk_level": str(row["risk_level"]),
        "customer_segment": str(row["customer_segment"]),
        "recommendations": recommendations,
        "processed_row": row,
    }
