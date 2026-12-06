"""
Model Training Module for AI Customer Churn Predictor.

Handles stratified train/test splitting, train-only preprocessing fitting,
class imbalance detection and SMOTE resampling (strictly on training data only),
training multiple classification models (Logistic Regression, Decision Tree,
Random Forest, Gradient Boosting, XGBoost), and persisting the best pipeline bundle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False

from modules.feature_engineering import (
    build_preprocessor,
    engineer_features,
    get_encoded_feature_names,
)


class ModelTrainingError(RuntimeError):
    """Raised when dataset splitting, resampling, or model training fails."""


AVAILABLE_MODEL_NAMES: List[str] = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Gradient Boosting",
] + (["XGBoost"] if XGBOOST_AVAILABLE else [])


@dataclass
class TrainingBundle:
    """Complete training session artifact containing fitted preprocessor, models, and split data."""

    preprocessor: Any
    models: Dict[str, Any]
    feature_names: List[str]
    raw_feature_columns: List[str]
    numeric_columns: List[str]
    categorical_columns: List[str]
    engineered_features: List[str]
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train_processed: np.ndarray
    X_test_processed: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    y_train_resampled: np.ndarray
    X_train_resampled: np.ndarray
    test_customer_ids: pd.Series
    imbalance_info: Dict[str, Any]
    training_errors: Dict[str, str] = field(default_factory=dict)


def analyze_class_imbalance(y: Union[pd.Series, np.ndarray]) -> Dict[str, Any]:
    """Compute class counts, percentages, and imbalance ratio."""
    arr = np.asarray(y, dtype=int)
    total = int(len(arr))
    churned = int((arr == 1).sum())
    retained = int((arr == 0).sum())
    churn_pct = round((churned / total) * 100, 2) if total > 0 else 0.0
    non_churn_pct = round((retained / total) * 100, 2) if total > 0 else 0.0
    minority = min(churned, retained)
    majority = max(churned, retained)
    imbalance_ratio = round(majority / minority, 2) if minority > 0 else float("inf")

    return {
        "total": total,
        "churned": churned,
        "non_churned": retained,
        "churn_pct": churn_pct,
        "non_churn_pct": non_churn_pct,
        "imbalance_ratio": imbalance_ratio,
        "is_imbalanced": churn_pct < 40.0 or churn_pct > 60.0,
    }


def _create_model(
    model_name: str,
    use_class_weight: bool = False,
    scale_pos_weight: float = 1.0,
    random_state: int = 42,
) -> Any:
    """Instantiate a classification model by name with optional class weighting."""
    class_weight = "balanced" if use_class_weight else None

    if model_name == "Logistic Regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=random_state,
        )
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=10,
            class_weight=class_weight,
            random_state=random_state,
        )
    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=1,
        )
    if model_name == "Gradient Boosting":
        return GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=4,
            random_state=random_state,
        )
    if model_name == "XGBoost":
        if not XGBOOST_AVAILABLE or XGBClassifier is None:
            raise ModelTrainingError("XGBoost is not installed in the current Python environment.")
        return XGBClassifier(
            n_estimators=180,
            learning_rate=0.08,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight if use_class_weight else 1.0,
            eval_metric="logloss",
            random_state=random_state,
        )
    raise ModelTrainingError(f"Unknown model name: '{model_name}'")


def apply_smote_train_only(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Apply SMOTE strictly to training features and labels.

    Safely adapts k_neighbors when minority class count is small, and raises
    a descriptive ModelTrainingError if SMOTE cannot be applied.
    """
    unique, counts = np.unique(y_train, return_counts=True)
    if len(unique) < 2:
        raise ModelTrainingError("Training split contains only one class; SMOTE requires at least two classes.")

    minority_count = int(counts.min())
    majority_count = int(counts.max())
    before = analyze_class_imbalance(y_train)

    if minority_count == majority_count:
        return X_train, y_train, {
            "applied": False,
            "reason": "Training data is already balanced.",
            "before": before,
            "after": before,
        }

    if minority_count < 2:
        raise ModelTrainingError(
            "SMOTE cannot run because the minority class in the training split has fewer than 2 samples."
        )

    k_neighbors = min(5, minority_count - 1)
    try:
        smote = SMOTE(k_neighbors=k_neighbors, random_state=random_state)
        X_res, y_res = smote.fit_resample(X_train, y_train)
    except Exception as exc:
        raise ModelTrainingError(f"SMOTE resampling failed: {exc}") from exc

    after = analyze_class_imbalance(y_res)
    return X_res, y_res, {
        "applied": True,
        "k_neighbors": k_neighbors,
        "before": before,
        "after": after,
    }


def train_models(
    X_clean: pd.DataFrame,
    y: pd.Series,
    customer_ids: Optional[pd.Series] = None,
    selected_models: Optional[List[str]] = None,
    test_size: float = 0.2,
    imbalance_strategy: str = "SMOTE",
    random_state: int = 42,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> TrainingBundle:
    """
    Execute leak-free feature engineering, stratified train-test split, train-only
    preprocessor fitting, optional SMOTE/class weights, and multi-model training.

    Args:
        imbalance_strategy: One of 'SMOTE', 'Class Weights', or 'None'.
    """
    if len(X_clean) < 30:
        raise ModelTrainingError(
            f"Insufficient training records ({len(X_clean)}). Provide at least 30 records for reliable splitting and training."
        )

    if not 0.1 <= test_size <= 0.4:
        raise ModelTrainingError("test_size must be between 0.10 and 0.40.")

    if customer_ids is None:
        customer_ids = pd.Series([f"ROW-{i + 1}" for i in range(len(X_clean))], name="customer_id")

    y_arr = np.asarray(y, dtype=int)
    class_counts = np.bincount(y_arr)
    if len(class_counts) < 2 or class_counts.min() < 2:
        raise ModelTrainingError(
            "Both churned and non-churned classes must have at least 2 records for stratified splitting."
        )

    # Row-wise deterministic feature engineering
    X_feat, engineered_features = engineer_features(X_clean)

    # Stratified split BEFORE any imputation, scaling, encoding, or SMOTE
    indices = np.arange(len(X_feat))
    try:
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            stratify=y_arr,
            random_state=random_state,
        )
    except ValueError as exc:
        raise ModelTrainingError(f"Stratified train-test split failed: {exc}") from exc

    X_train_raw = X_feat.iloc[train_idx].reset_index(drop=True)
    X_test_raw = X_feat.iloc[test_idx].reset_index(drop=True)
    y_train = y_arr[train_idx]
    y_test = y_arr[test_idx]
    test_customer_ids = customer_ids.iloc[test_idx].reset_index(drop=True)

    # Fit preprocessor ONLY on X_train_raw
    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X_train_raw)
    X_train_proc = preprocessor.fit_transform(X_train_raw)
    X_test_proc = preprocessor.transform(X_test_raw)
    feature_names = get_encoded_feature_names(preprocessor)

    overall_imbalance = analyze_class_imbalance(y_arr)
    train_before = analyze_class_imbalance(y_train)
    test_dist = analyze_class_imbalance(y_test)

    strategy_norm = imbalance_strategy.strip().lower()
    use_class_weight = strategy_norm == "class weights"

    if strategy_norm == "smote":
        X_train_fit, y_train_fit, smote_details = apply_smote_train_only(
            X_train_proc, y_train, random_state=random_state
        )
        imbalance_info = {
            "strategy": "SMOTE (Training Data Only)",
            "overall": overall_imbalance,
            "train_before": train_before,
            "train_after": smote_details["after"],
            "test": test_dist,
            "smote_applied": smote_details["applied"],
            "smote_note": smote_details.get("reason", f"Applied with k_neighbors={smote_details.get('k_neighbors')}"),
        }
    elif strategy_norm == "class weights":
        X_train_fit, y_train_fit = X_train_proc, y_train
        imbalance_info = {
            "strategy": "Class Weights (Balanced)",
            "overall": overall_imbalance,
            "train_before": train_before,
            "train_after": train_before,
            "test": test_dist,
            "smote_applied": False,
            "smote_note": "Class weights applied inside supported estimators; training rows unchanged.",
        }
    else:
        X_train_fit, y_train_fit = X_train_proc, y_train
        imbalance_info = {
            "strategy": "None (Original Distribution)",
            "overall": overall_imbalance,
            "train_before": train_before,
            "train_after": train_before,
            "test": test_dist,
            "smote_applied": False,
            "smote_note": "No resampling or class weighting applied.",
        }

    models_to_train = selected_models or list(AVAILABLE_MODEL_NAMES)
    if not models_to_train:
        raise ModelTrainingError("Select at least one classification model to train.")

    neg_count = int((y_train_fit == 0).sum())
    pos_count = max(int((y_train_fit == 1).sum()), 1)
    scale_pos_weight = round(neg_count / pos_count, 4)

    trained_models: Dict[str, Any] = {}
    training_errors: Dict[str, str] = {}
    total_models = len(models_to_train)

    for idx, model_name in enumerate(models_to_train, start=1):
        if progress_callback:
            progress_callback(model_name, idx, total_models)
        try:
            clf = _create_model(
                model_name=model_name,
                use_class_weight=use_class_weight,
                scale_pos_weight=scale_pos_weight,
                random_state=random_state,
            )
            clf.fit(X_train_fit, y_train_fit)
            trained_models[model_name] = clf
        except Exception as exc:
            training_errors[model_name] = str(exc)

    if not trained_models:
        raise ModelTrainingError(f"All models failed to train: {training_errors}")

    return TrainingBundle(
        preprocessor=preprocessor,
        models=trained_models,
        feature_names=feature_names,
        raw_feature_columns=list(X_clean.columns),
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        engineered_features=engineered_features,
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        X_train_processed=X_train_proc,
        X_test_processed=X_test_proc,
        y_train=y_train,
        y_test=y_test,
        X_train_resampled=X_train_fit,
        y_train_resampled=y_train_fit,
        test_customer_ids=test_customer_ids,
        imbalance_info=imbalance_info,
        training_errors=training_errors,
    )


def save_model_artifact(
    bundle: TrainingBundle,
    best_model_name: str,
    evaluation_df: Optional[pd.DataFrame] = None,
    save_path: Union[str, Path] = "models/best_model.pkl",
) -> Path:
    """
    Save the best trained model together with the fitted preprocessor and metadata
    so future predictions apply the exact same transformations as training.
    """
    if best_model_name not in bundle.models:
        raise ModelTrainingError(f"Best model '{best_model_name}' was not found in trained models.")

    artifact = {
        "best_model_name": best_model_name,
        "model": bundle.models[best_model_name],
        "preprocessor": bundle.preprocessor,
        "feature_names": bundle.feature_names,
        "raw_feature_columns": bundle.raw_feature_columns,
        "numeric_columns": bundle.numeric_columns,
        "categorical_columns": bundle.categorical_columns,
        "engineered_features": bundle.engineered_features,
        "imbalance_info": bundle.imbalance_info,
        "evaluation_summary": evaluation_df.to_dict(orient="records") if evaluation_df is not None else [],
    }

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path)
    return out_path


def load_model_artifact(model_path: Union[str, Path] = "models/best_model.pkl") -> Dict[str, Any]:
    """Load a persisted model artifact bundle from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved model artifact not found at: {path}")
    return joblib.load(path)
