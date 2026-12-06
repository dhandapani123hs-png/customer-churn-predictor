"""
Data Preprocessing Module for AI Customer Churn Predictor.

Handles column normalization, duplicate removal, data type coercion,
invalid numerical cleanup, categorical standardization, target encoding,
and ID preservation without leaking test distribution statistics.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class PreprocessingError(ValueError):
    """Raised when dataset cleaning or target normalization fails."""


ID_COLUMN_CANDIDATES = {"customer_id", "customerid", "cust_id", "id"}

NON_NEGATIVE_NUMERIC_COLS = {
    "age",
    "tenure_months",
    "tenure",
    "monthly_charges",
    "total_charges",
    "support_calls",
    "late_payments",
    "satisfaction_score",
}

CANONICAL_COLUMN_ALIASES = {
    "customerid": "customer_id",
    "cust_id": "customer_id",
    "tenure": "tenure_months",
    "tenure_month": "tenure_months",
    "monthlycharges": "monthly_charges",
    "totalcharges": "total_charges",
    "contract": "contract_type",
    "paymentmethod": "payment_method",
    "internetservice": "internet_service",
    "techsupport": "tech_support",
    "technical_support": "tech_support",
    "onlinesecurity": "online_security",
    "streamingservices": "streaming_services",
    "supportcalls": "support_calls",
    "number_of_support_calls": "support_calls",
    "satisfactionscore": "satisfaction_score",
    "customer_satisfaction_score": "satisfaction_score",
    "latepayments": "late_payments",
}

CATEGORICAL_VALUE_NORMALIZATION = {
    "yes": "Yes",
    "y": "Yes",
    "true": "Yes",
    "no": "No",
    "n": "No",
    "false": "No",
    "male": "Male",
    "m": "Male",
    "female": "Female",
    "f": "Female",
    "non-binary": "Non-Binary",
    "non binary": "Non-Binary",
    "month-to-month": "Month-to-month",
    "month to month": "Month-to-month",
    "one year": "One year",
    "1 year": "One year",
    "two year": "Two year",
    "2 year": "Two year",
    "fiber optic": "Fiber optic",
    "dsl": "DSL",
    "electronic check": "Electronic check",
    "mailed check": "Mailed check",
    "bank transfer": "Bank transfer",
    "bank transfer (automatic)": "Bank transfer",
    "credit card": "Credit card",
    "credit card (automatic)": "Credit card",
    "no internet service": "No internet service",
}


def standardize_column_name(col: str) -> str:
    """Convert column names to clean snake_case and map common aliases."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", str(col).strip().lower()).strip("_")
    return CANONICAL_COLUMN_ALIASES.get(cleaned, cleaned)


def normalize_target(series: pd.Series) -> pd.Series:
    """
    Convert binary churn labels ('Yes'/'No', 1/0, True/False, etc.) to integers {0, 1}.
    """
    positive_tokens = {"yes", "y", "1", "1.0", "true", "churn", "churned"}
    negative_tokens = {"no", "n", "0", "0.0", "false", "retained", "stay", "stayed"}

    mapped: List[int] = []
    for val in series:
        if pd.isna(val):
            raise PreprocessingError("Target column contains missing values after filtering.")
        token = str(val).strip().lower()
        if token in positive_tokens:
            mapped.append(1)
        elif token in negative_tokens:
            mapped.append(0)
        else:
            raise PreprocessingError(
                f"Unsupported value '{val}' in target column. Expected binary labels such as Yes/No or 1/0."
            )

    result = pd.Series(mapped, index=series.index, name="churn", dtype=int)
    if result.nunique() < 2:
        raise PreprocessingError(
            "Target column contains only one class after cleaning. Both churned and non-churned records are required."
        )
    return result


def _coerce_numeric_like_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Convert string/object columns that are predominantly numeric (e.g. 'total_charges' with blanks)
    into float dtype so numeric imputation and feature engineering handle them cleanly.
    """
    converted_cols: List[str] = []
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
            stripped = out[col].astype(str).str.strip()
            non_empty = stripped[~stripped.isin(["", "nan", "None", "null", "NA", "N/A"])]
            if len(non_empty) == 0:
                continue
            numeric_parsed = pd.to_numeric(non_empty, errors="coerce")
            valid_ratio = numeric_parsed.notna().mean()
            if valid_ratio >= 0.85 or col in NON_NEGATIVE_NUMERIC_COLS:
                if valid_ratio >= 0.5:
                    out[col] = pd.to_numeric(out[col], errors="coerce")
                    converted_cols.append(col)
    return out, converted_cols


def clean_dataset(
    df: pd.DataFrame,
    target_col: str = "churn",
    is_training: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any], pd.Series, Optional[pd.Series]]:
    """
    Clean customer records while preventing data leakage.

    Note: Missing feature values are intentionally left as NaN for train-only
    imputation inside the scikit-learn preprocessing pipeline.

    Returns:
        X_clean: Feature DataFrame without ID or target columns.
        report: Dictionary summarizing all cleaning operations performed.
        customer_ids: Series of customer identifiers (auto-generated if absent).
        y: Binary target Series (0/1) when is_training=True, else None.
    """
    if df is None or df.empty:
        raise PreprocessingError("Cannot preprocess an empty dataset.")

    working = df.copy()
    original_rows = int(len(working))

    # Standardize column names cleanly
    working.columns = [standardize_column_name(c) for c in working.columns]

    # Strip whitespace in object/string columns and convert blank strings to NaN
    for col in working.columns:
        if pd.api.types.is_object_dtype(working[col]) or pd.api.types.is_string_dtype(working[col]):
            working[col] = working[col].apply(
                lambda x: np.nan if pd.isna(x) or str(x).strip() == "" else str(x).strip()
            )

    # Remove exact duplicate rows during training/batch analysis
    duplicates_removed = 0
    if is_training:
        before_dup = len(working)
        working = working.drop_duplicates().reset_index(drop=True)
        duplicates_removed = int(before_dup - len(working))

    # Extract target if training
    y: Optional[pd.Series] = None
    target_missing_dropped = 0
    norm_target = standardize_column_name(target_col)
    if is_training:
        if norm_target not in working.columns:
            raise PreprocessingError(f"Target column '{target_col}' is missing from the dataset.")
        missing_target_mask = working[norm_target].isna()
        target_missing_dropped = int(missing_target_mask.sum())
        if target_missing_dropped > 0:
            working = working.loc[~missing_target_mask].reset_index(drop=True)
        if working.empty:
            raise PreprocessingError("No records remain after dropping rows with missing churn labels.")
        y = normalize_target(working[norm_target])
        working = working.drop(columns=[norm_target])
    elif norm_target in working.columns:
        # Never allow target column inside prediction features
        working = working.drop(columns=[norm_target])

    # Extract and drop customer ID columns to avoid memorizing IDs
    id_cols_found = [col for col in working.columns if col in ID_COLUMN_CANDIDATES]
    if id_cols_found:
        customer_ids = working[id_cols_found[0]].fillna("UNKNOWN").astype(str)
        working = working.drop(columns=id_cols_found)
    else:
        customer_ids = pd.Series([f"ROW-{i + 1}" for i in range(len(working))], name="customer_id")

    if working.shape[1] == 0:
        raise PreprocessingError("No usable feature columns remain after removing ID and target columns.")

    # Coerce numeric-like string columns
    working, coerced_cols = _coerce_numeric_like_columns(working)

    # Handle invalid negative numerical values by converting them to NaN (imputed later on train split)
    invalid_numeric_fixed: Dict[str, int] = {}
    for col in working.select_dtypes(include=[np.number]).columns:
        if col in NON_NEGATIVE_NUMERIC_COLS:
            neg_mask = working[col] < 0
            neg_count = int(neg_mask.sum())
            if neg_count > 0:
                working.loc[neg_mask, col] = np.nan
                invalid_numeric_fixed[col] = neg_count

    # Bound satisfaction_score to [1, 5] if values are out of range
    if "satisfaction_score" in working.columns and pd.api.types.is_numeric_dtype(working["satisfaction_score"]):
        out_of_range = (working["satisfaction_score"] < 1) | (working["satisfaction_score"] > 5)
        if out_of_range.any():
            invalid_numeric_fixed["satisfaction_score_out_of_range"] = int(out_of_range.sum())
            working["satisfaction_score"] = working["satisfaction_score"].clip(lower=1, upper=5)

    # Standardize inconsistent categorical casing/tokens
    categorical_standardized: List[str] = []
    for col in working.select_dtypes(exclude=[np.number]).columns:
        before_unique = working[col].nunique(dropna=True)
        working[col] = working[col].apply(
            lambda v: np.nan
            if pd.isna(v)
            else CATEGORICAL_VALUE_NORMALIZATION.get(str(v).strip().lower(), str(v).strip())
        )
        after_unique = working[col].nunique(dropna=True)
        if after_unique != before_unique:
            categorical_standardized.append(col)

    missing_summary = {
        col: int(cnt) for col, cnt in working.isna().sum().items() if int(cnt) > 0
    }

    report: Dict[str, Any] = {
        "original_rows": original_rows,
        "cleaned_rows": int(len(working)),
        "duplicates_removed": duplicates_removed,
        "target_missing_dropped": target_missing_dropped,
        "id_columns_removed": id_cols_found,
        "coerced_numeric_columns": coerced_cols,
        "invalid_numeric_fixed": invalid_numeric_fixed,
        "categorical_standardized": categorical_standardized,
        "missing_values_remaining_for_pipeline_imputation": missing_summary,
        "feature_columns": list(working.columns),
    }

    return working, report, customer_ids, y
