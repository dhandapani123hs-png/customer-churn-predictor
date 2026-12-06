"""
Retention Recommendation Engine for AI Customer Churn Predictor.

Implements rule-based retention recommendations for individual customers and
high-risk customer cohorts, returning priority level, suggested action, and rationale.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd


PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def _safe_float(val: Any) -> Optional[float]:
    """Convert value to float safely, returning None for missing or invalid entries."""
    if val is None or pd.isna(val):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _safe_str(val: Any) -> str:
    """Normalize string values safely."""
    if val is None or pd.isna(val):
        return ""
    return str(val).strip().lower()


def generate_customer_recommendations(
    customer_row: Any,
    churn_probability: Optional[float] = None,
) -> List[Dict[str, str]]:
    """
    Generate prioritized retention recommendations for a single customer record
    (dict or pandas Series).
    """
    recs: List[Dict[str, str]] = []

    contract = _safe_str(customer_row.get("contract_type"))
    tenure = _safe_float(customer_row.get("tenure_months"))
    satisfaction = _safe_float(customer_row.get("satisfaction_score"))
    monthly_charges = _safe_float(customer_row.get("monthly_charges"))
    support_calls = _safe_float(customer_row.get("support_calls"))
    late_payments = _safe_float(customer_row.get("late_payments"))

    # Rule 1: Month-to-Month Contract
    if "month-to-month" in contract or "month to month" in contract:
        recs.append(
            {
                "rule": "Month-to-Month Contract",
                "priority": "High",
                "action": "Offer an annual contract discount.",
                "reason": "Customers with short-term contracts may have higher churn risk.",
            }
        )

    # Rule 2: New Customers
    if tenure is not None and tenure <= 6:
        recs.append(
            {
                "rule": "New Customers",
                "priority": "High" if (churn_probability or 0) >= 0.6 else "Medium",
                "action": "Assign a dedicated account manager.",
                "reason": "New customers may require additional onboarding support.",
            }
        )

    # Rule 3: Low Satisfaction
    if satisfaction is not None and satisfaction <= 2:
        recs.append(
            {
                "rule": "Low Satisfaction",
                "priority": "High",
                "action": "Schedule an immediate customer service call.",
                "reason": "Low satisfaction indicates possible customer issues.",
            }
        )

    # Rule 4: High Monthly Charges
    if monthly_charges is not None and monthly_charges >= 70:
        recs.append(
            {
                "rule": "High Monthly Charges",
                "priority": "Medium",
                "action": "Offer a suitable loyalty discount or alternative plan.",
                "reason": "High charges may increase price sensitivity.",
            }
        )

    # Rule 5: Frequent Support Calls
    if support_calls is not None and support_calls >= 3:
        recs.append(
            {
                "rule": "Frequent Support Calls",
                "priority": "High",
                "action": "Investigate and resolve recurring issues.",
                "reason": "Repeated support requests may indicate unresolved problems.",
            }
        )

    # Rule 6: Late Payments
    if late_payments is not None and late_payments >= 2:
        recs.append(
            {
                "rule": "Late Payments",
                "priority": "Medium",
                "action": "Provide flexible payment options.",
                "reason": "Payment difficulties may contribute to churn.",
            }
        )

    # Rule 7: Limited Services
    internet = _safe_str(customer_row.get("internet_service"))
    tech = _safe_str(customer_row.get("tech_support"))
    sec = _safe_str(customer_row.get("online_security"))
    stream = _safe_str(customer_row.get("streaming_services"))
    active_addons = sum(1 for val in (tech, sec, stream) if val in {"yes", "1", "true"})
    has_internet = internet not in {"", "no", "none", "nan"}
    if (has_internet and active_addons <= 1) or (not has_internet and internet in {"no", "none"}):
        recs.append(
            {
                "rule": "Limited Services",
                "priority": "Low" if (churn_probability or 0) < 0.7 else "Medium",
                "action": "Recommend relevant additional services.",
                "reason": "Suitable service bundles may improve customer engagement.",
            }
        )

    # Fallback recommendation if no rule fired
    if not recs:
        if churn_probability is not None and churn_probability >= 0.40:
            recs.append(
                {
                    "rule": "Elevated Churn Probability",
                    "priority": "Medium",
                    "action": "Send a proactive check-in survey and personalized loyalty perk.",
                    "reason": "Model score indicates moderate-to-high attrition probability despite standard profile metrics.",
                }
            )
        else:
            recs.append(
                {
                    "rule": "Healthy Customer Profile",
                    "priority": "Low",
                    "action": "Maintain standard engagement and quarterly value updates.",
                    "reason": "Customer shows low churn signals and stable service usage.",
                }
            )

    recs.sort(key=lambda r: PRIORITY_ORDER.get(r["priority"], 99))
    return recs


def summarize_group_recommendations(
    predictions_df: pd.DataFrame,
    risk_filter: str = "High Risk",
) -> pd.DataFrame:
    """
    Aggregate triggered retention recommendations across a target risk group
    (e.g., all High Risk customers) to prioritize company-wide retention campaigns.
    """
    if predictions_df is None or predictions_df.empty:
        return pd.DataFrame(columns=["Rule", "Priority", "Suggested Action", "Reason", "Affected Customers", "Share (%)"])

    if risk_filter and risk_filter != "All" and "risk_level" in predictions_df.columns:
        cohort = predictions_df[predictions_df["risk_level"] == risk_filter]
    else:
        cohort = predictions_df

    if cohort.empty:
        return pd.DataFrame(columns=["Rule", "Priority", "Suggested Action", "Reason", "Affected Customers", "Share (%)"])

    counts: Dict[str, Dict[str, Any]] = {}
    total_cohort = len(cohort)

    for _, row in cohort.iterrows():
        prob = _safe_float(row.get("churn_probability"))
        recs = generate_customer_recommendations(row, churn_probability=prob)
        seen_rules = set()
        for rec in recs:
            rule = rec["rule"]
            if rule in seen_rules:
                continue
            seen_rules.add(rule)
            if rule not in counts:
                counts[rule] = {
                    "Rule": rule,
                    "Priority": rec["priority"],
                    "Suggested Action": rec["action"],
                    "Reason": rec["reason"],
                    "Affected Customers": 0,
                }
            counts[rule]["Affected Customers"] += 1

    summary_rows = list(counts.values())
    for item in summary_rows:
        item["Share (%)"] = round((item["Affected Customers"] / total_cohort) * 100, 1)

    summary_df = pd.DataFrame(summary_rows)
    summary_df["_prio_rank"] = summary_df["Priority"].map(PRIORITY_ORDER).fillna(99)
    summary_df = (
        summary_df.sort_values(by=["_prio_rank", "Affected Customers"], ascending=[True, False])
        .drop(columns=["_prio_rank"])
        .reset_index(drop=True)
    )
    return summary_df
