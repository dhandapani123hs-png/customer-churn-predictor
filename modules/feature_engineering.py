"""
Feature Engineering and Encoding Module for AI Customer Churn Predictor.

Generates domain-driven customer churn features deterministically per row
and builds a scikit-learn ColumnTransformer that fits imputation, scaling,
and One-Hot Encoding strictly on training data.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ENGINEERED_FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "tenure_years": "Customer tenure converted from months to years (tenure_months / 12).",
    "avg_monthly_charge": "Average historical monthly spend (total_charges / max(tenure_months, 1)).",
    "support_calls_per_month": "Frequency of support contacts per month of tenure.",
    "is_high_value": "Binary flag (1/0) indicating high monthly spend (>= $70).",
    "is_new_customer": "Binary flag (1/0) for early-lifecycle customers (tenure <= 6 months).",
    "has_multiple_services": "Binary flag (1/0) indicating adoption of 2 or more active services/add-ons.",
}


def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Create domain-specific customer churn features without target or cross-row leakage.

    Works gracefully even if a custom uploaded CSV only includes a subset of columns.
    """
    out = df.copy()
    created_features: List[str] = []

    if "tenure_months" in out.columns and pd.api.types.is_numeric_dtype(out["tenure_months"]):
        tenure_safe = out["tenure_months"].clip(lower=1)
        out["tenure_years"] = np.round(out["tenure_months"] / 12.0, 3)
        created_features.append("tenure_years")

        out["is_new_customer"] = np.where(
            out["tenure_months"].isna(),
            np.nan,
            (out["tenure_months"] <= 6).astype(float),
        )
        created_features.append("is_new_customer")

        if "total_charges" in out.columns and pd.api.types.is_numeric_dtype(out["total_charges"]):
            out["avg_monthly_charge"] = np.round(out["total_charges"] / tenure_safe, 2)
            created_features.append("avg_monthly_charge")

        if "support_calls" in out.columns and pd.api.types.is_numeric_dtype(out["support_calls"]):
            out["support_calls_per_month"] = np.round(out["support_calls"] / tenure_safe, 3)
            created_features.append("support_calls_per_month")

    if "monthly_charges" in out.columns and pd.api.types.is_numeric_dtype(out["monthly_charges"]):
        out["is_high_value"] = np.where(
            out["monthly_charges"].isna(),
            np.nan,
            (out["monthly_charges"] >= 70.0).astype(float),
        )
        created_features.append("is_high_value")

    # Count active services if at least two service columns exist
    service_cols = [
        c
        for c in ("internet_service", "tech_support", "online_security", "streaming_services")
        if c in out.columns
    ]
    if len(service_cols) >= 2:
        service_count = pd.Series(0, index=out.index, dtype=int)
        for col in service_cols:
            vals = out[col].astype(str).str.strip().str.lower()
            if col == "internet_service":
                active = ~vals.isin(["no", "nan", "none", ""])
            else:
                active = vals.isin(["yes", "1", "true"])
            service_count = service_count + active.astype(int)
        out["has_multiple_services"] = (service_count >= 2).astype(float)
        created_features.append("has_multiple_services")

    return out, created_features


def build_preprocessor(X_train: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """
    Build an unfitted scikit-learn ColumnTransformer using column types inferred from X_train.

    Numeric columns: median imputation + StandardScaler.
    Categorical columns: most-frequent imputation + OneHotEncoder(handle_unknown='ignore').
    """
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    transformers = []
    if numeric_cols:
        num_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipeline, numeric_cols))

    if categorical_cols:
        cat_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, numeric_cols, categorical_cols


def get_encoded_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Extract clean human-readable feature names from a fitted ColumnTransformer."""
    names: List[str] = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder" and transformer == "drop":
            continue
        if name == "num":
            names.extend([str(c) for c in cols])
        elif name == "cat":
            encoder = transformer.named_steps["encoder"]
            encoded = encoder.get_feature_names_out(cols)
            names.extend([str(c) for c in encoded])
    return names
