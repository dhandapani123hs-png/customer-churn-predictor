"""
Data Loader Module for AI Customer Churn Predictor.

Handles sample customer dataset generation, CSV file loading with validation,
target column detection, and exploratory dataset inspection.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Union

import numpy as np
import pandas as pd


class DataLoadError(ValueError):
    """Raised when an uploaded or local CSV dataset cannot be loaded or validated."""


class TargetColumnMissingError(DataLoadError):
    """Raised when the required target column ('churn') is missing from the dataset."""


EXPECTED_SCHEMA_COLUMNS = [
    "customer_id",
    "age",
    "gender",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "contract_type",
    "payment_method",
    "internet_service",
    "tech_support",
    "online_security",
    "streaming_services",
    "support_calls",
    "satisfaction_score",
    "late_payments",
    "churn",
]


def generate_sample_dataset(
    n_customers: int = 1200,
    random_state: int = 42,
    save_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic customer dataset for churn analysis.

    Churn probabilities are derived from realistic domain signals (short tenure,
    month-to-month contracts, high monthly charges, frequent support calls,
    low satisfaction, late payments, and lack of support/security add-ons)
    so trained models learn genuine patterns without hardcoded accuracy.
    """
    if n_customers < 50:
        raise ValueError("Sample dataset must contain at least 50 customers.")

    rng = np.random.default_rng(random_state)

    customer_ids = [f"CUST-{10001 + i}" for i in range(n_customers)]
    age = rng.integers(19, 76, size=n_customers)
    gender = rng.choice(["Male", "Female", "Non-Binary"], size=n_customers, p=[0.49, 0.49, 0.02])

    tenure_months = rng.integers(1, 73, size=n_customers)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_customers,
        p=[0.54, 0.25, 0.21],
    )
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_customers,
        p=[0.34, 0.20, 0.23, 0.23],
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_customers,
        p=[0.46, 0.36, 0.18],
    )

    # Services depend realistically on having internet service
    tech_support = np.where(
        internet_service == "No",
        "No internet service",
        rng.choice(["Yes", "No"], size=n_customers, p=[0.35, 0.65]),
    )
    online_security = np.where(
        internet_service == "No",
        "No internet service",
        rng.choice(["Yes", "No"], size=n_customers, p=[0.38, 0.62]),
    )
    streaming_services = np.where(
        internet_service == "No",
        "No internet service",
        rng.choice(["Yes", "No"], size=n_customers, p=[0.48, 0.52]),
    )

    # Monthly charges driven by internet tier and add-ons
    base_charge = np.where(
        internet_service == "Fiber optic",
        72.0,
        np.where(internet_service == "DSL", 46.0, 22.0),
    )
    addon_charge = (
        (tech_support == "Yes").astype(float) * 8.0
        + (online_security == "Yes").astype(float) * 7.5
        + (streaming_services == "Yes").astype(float) * 14.0
    )
    monthly_charges = np.round(
        np.clip(base_charge + addon_charge + rng.normal(0, 7.5, size=n_customers), 18.0, 130.0),
        2,
    )
    total_charges = np.round(
        np.maximum(monthly_charges * tenure_months + rng.normal(0, 25.0, size=n_customers), monthly_charges),
        2,
    )

    support_calls = rng.poisson(lam=np.where(contract_type == "Month-to-month", 2.1, 1.1), size=n_customers)
    support_calls = np.clip(support_calls, 0, 10)

    satisfaction_score = np.clip(
        np.round(
            4.0
            - 0.25 * support_calls
            - 0.45 * (contract_type == "Month-to-month").astype(float)
            + 0.35 * (tech_support == "Yes").astype(float)
            + rng.normal(0, 0.85, size=n_customers)
        ),
        1,
        5,
    ).astype(int)

    late_payments = rng.poisson(lam=np.where(payment_method == "Electronic check", 1.2, 0.5), size=n_customers)
    late_payments = np.clip(late_payments, 0, 6)

    # Logistic log-odds model for realistic imbalanced churn (~26%)
    logits = (
        -1.35
        + 1.35 * (contract_type == "Month-to-month").astype(float)
        - 0.85 * (contract_type == "Two year").astype(float)
        - 0.035 * tenure_months
        + 0.018 * (monthly_charges - 60.0)
        + 0.32 * support_calls
        - 0.55 * (satisfaction_score - 3.0)
        + 0.42 * late_payments
        + 0.50 * (internet_service == "Fiber optic").astype(float)
        - 0.45 * (tech_support == "Yes").astype(float)
        - 0.40 * (online_security == "Yes").astype(float)
        + 0.35 * (payment_method == "Electronic check").astype(float)
        + rng.normal(0, 0.45, size=n_customers)
    )
    churn_probs = 1.0 / (1.0 + np.exp(-logits))
    churn_flag = rng.binomial(1, churn_probs)
    churn = np.where(churn_flag == 1, "Yes", "No")

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "age": age,
            "gender": gender,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "internet_service": internet_service,
            "tech_support": tech_support,
            "online_security": online_security,
            "streaming_services": streaming_services,
            "support_calls": support_calls,
            "satisfaction_score": satisfaction_score,
            "late_payments": late_payments,
            "churn": churn,
        }
    )

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


def _read_csv_with_fallback(source: Union[str, Path, BinaryIO, bytes]) -> pd.DataFrame:
    """Read a CSV from a path, file-like object, or raw bytes with UTF-8/Latin-1 fallback."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataLoadError(f"File not found: {path}")
        if path.stat().st_size == 0:
            raise DataLoadError("The CSV file is empty (0 bytes).")
        raw_bytes = path.read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")

    if not raw_bytes or not raw_bytes.strip():
        raise DataLoadError("The uploaded CSV file is empty.")

    last_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            if df.empty or df.shape[1] == 0:
                raise DataLoadError("The CSV file contains headers or rows that resulted in an empty dataset.")
            return df
        except pd.errors.EmptyDataError as exc:
            raise DataLoadError("The CSV file has no columns or rows to parse.") from exc
        except pd.errors.ParserError as exc:
            raise DataLoadError(f"Invalid CSV format: {exc}") from exc
        except UnicodeDecodeError as exc:
            last_error = exc
            continue

    raise DataLoadError(f"Could not decode CSV file with supported encodings: {last_error}")


def detect_target_column(df: pd.DataFrame, target_col: str = "churn") -> str:
    """
    Find the target churn column (case-insensitive) and validate its presence.

    Raises TargetColumnMissingError if no matching column exists.
    """
    normalized_map = {str(col).strip().lower(): str(col) for col in df.columns}
    key = target_col.strip().lower()
    if key in normalized_map:
        return normalized_map[key]

    raise TargetColumnMissingError(
        f"Required target column '{target_col}' was not found in the dataset. "
        f"Available columns: {', '.join(map(str, df.columns))}"
    )


def load_csv_dataset(
    source: Union[str, Path, BinaryIO, bytes],
    require_target: bool = True,
    target_col: str = "churn",
) -> pd.DataFrame:
    """
    Load a CSV dataset, validate structure, and optionally verify the target column.
    """
    df = _read_csv_with_fallback(source)
    df.columns = [str(c).strip() for c in df.columns]

    if len(df) == 0:
        raise DataLoadError("The dataset contains 0 customer records.")

    if require_target:
        detected = detect_target_column(df, target_col=target_col)
        if detected != target_col:
            df = df.rename(columns={detected: target_col})

    return df


def inspect_dataset(df: pd.DataFrame, target_col: str = "churn") -> Dict[str, Any]:
    """
    Compute comprehensive exploratory statistics for the Dataset Analysis dashboard page.
    """
    columns_info = pd.DataFrame(
        {
            "Column": df.columns.astype(str),
            "Data Type": df.dtypes.astype(str).values,
            "Missing Count": df.isna().sum().values,
            "Missing (%)": np.round((df.isna().sum().values / max(len(df), 1)) * 100, 2),
            "Unique Values": [df[col].nunique(dropna=True) for col in df.columns],
        }
    )

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_summary = df[numeric_cols].describe().T.round(2) if numeric_cols else pd.DataFrame()

    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    categorical_summary = df[categorical_cols].describe().T if categorical_cols else pd.DataFrame()

    target_distribution: Dict[str, Any] = {}
    matching_targets = [c for c in df.columns if str(c).strip().lower() == target_col.lower()]
    if matching_targets:
        t_col = matching_targets[0]
        vc = df[t_col].astype(str).str.strip().value_counts(dropna=False)
        total = len(df)
        target_distribution = {
            "column": t_col,
            "counts": vc.to_dict(),
            "percentages": {k: round((v / total) * 100, 2) for k, v in vc.items()} if total > 0 else {},
        }

    return {
        "total_customers": int(len(df)),
        "total_columns": int(df.shape[1]),
        "columns_info": columns_info,
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_count": int(df.duplicated().sum()),
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "target_distribution": target_distribution,
        "preview": df.head(10),
    }
