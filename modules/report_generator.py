"""
Report Generation and Export Module for AI Customer Churn Predictor.

Builds structured TXT and optional PDF churn prediction reports covering dataset
overview, preprocessing, model performance, best model selection, risk analysis,
feature importance, and retention recommendations.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

try:
    from fpdf import FPDF

    FPDF_AVAILABLE = True
except ImportError:
    FPDF = None
    FPDF_AVAILABLE = False


def build_text_report(
    dataset_name: str,
    dataset_info: Dict[str, Any],
    preprocessing_report: Dict[str, Any],
    engineered_features: List[str],
    imbalance_info: Dict[str, Any],
    evaluation_results: Dict[str, Any],
    risk_summary: Dict[str, Any],
    importance_df: pd.DataFrame,
    group_recommendations_df: pd.DataFrame,
) -> str:
    """Build a comprehensive plain-text customer churn prediction report (Sections A-G)."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    comp_df: pd.DataFrame = evaluation_results["comparison_df"]
    best_model = evaluation_results["best_model_name"]
    best_row = comp_df[comp_df["Model"] == best_model].iloc[0]

    overall_imb = imbalance_info.get("overall", {})
    train_before = imbalance_info.get("train_before", {})
    train_after = imbalance_info.get("train_after", {})

    lines: List[str] = [
        "=" * 78,
        "AI CUSTOMER CHURN PREDICTOR - COMPREHENSIVE ANALYSIS REPORT",
        "Task ID: AI-DS-006 | Student Code: DAS015103 | Data Alcott Systems",
        f"Generated On: {timestamp}",
        "=" * 78,
        "",
        "A. DATASET OVERVIEW",
        "-" * 78,
        f"Dataset Name           : {dataset_name}",
        f"Total Customer Records : {dataset_info.get('total_customers', 'N/A')}",
        f"Total Columns          : {dataset_info.get('total_columns', 'N/A')}",
        f"Missing Values Found   : {dataset_info.get('missing_values_total', 0)}",
        f"Duplicate Rows Found   : {dataset_info.get('duplicate_count', 0)}",
        f"Overall Churn Rate     : {overall_imb.get('churn_pct', 'N/A')}% "
        f"({overall_imb.get('churned', 0)} churned / {overall_imb.get('non_churned', 0)} retained)",
        "",
        "B. DATA PREPROCESSING & FEATURE ENGINEERING",
        "-" * 78,
        f"Cleaned Records Used   : {preprocessing_report.get('cleaned_rows', 'N/A')}",
        f"Duplicates Removed     : {preprocessing_report.get('duplicates_removed', 0)}",
        f"ID Columns Excluded    : {', '.join(preprocessing_report.get('id_columns_removed', [])) or 'None'}",
        f"Engineered Features    : {', '.join(engineered_features) if engineered_features else 'None'}",
        "Encoding & Scaling     : Train-only Median Imputation + StandardScaler (numeric); "
        "Most-Frequent Imputation + OneHotEncoder (categorical)",
        f"Imbalance Strategy     : {imbalance_info.get('strategy', 'N/A')}",
        f"Train Split Before     : Churned={train_before.get('churned', 0)} ({train_before.get('churn_pct', 0)}%), "
        f"Retained={train_before.get('non_churned', 0)} ({train_before.get('non_churn_pct', 0)}%)",
        f"Train Split After      : Churned={train_after.get('churned', 0)} ({train_after.get('churn_pct', 0)}%), "
        f"Retained={train_after.get('non_churned', 0)} ({train_after.get('non_churn_pct', 0)}%)",
        "",
        "C. MODEL PERFORMANCE COMPARISON (UNSEEN TEST SET)",
        "-" * 78,
        comp_df.to_string(index=False),
        "",
        "D. BEST MODEL SELECTION",
        "-" * 78,
        f"Selected Best Model    : {best_model}",
        f"Accuracy               : {best_row['Accuracy']:.4f}",
        f"Precision              : {best_row['Precision']:.4f}",
        f"Recall                 : {best_row['Recall']:.4f}",
        f"F1-score               : {best_row['F1-score']:.4f}",
        f"ROC-AUC                : {best_row['ROC-AUC']:.4f}",
        f"Selection Reason       : {evaluation_results.get('selection_reason', '')}",
        "",
        "E. CUSTOMER RISK ANALYSIS",
        "-" * 78,
        f"Total Scored Customers : {risk_summary.get('total_customers', 0)}",
        f"High Risk (>= 70%)     : {risk_summary.get('high_risk_count', 0)} ({risk_summary.get('high_risk_pct', 0)}%)",
        f"Medium Risk (40%-69%)  : {risk_summary.get('medium_risk_count', 0)} ({risk_summary.get('medium_risk_pct', 0)}%)",
        f"Low Risk (< 40%)       : {risk_summary.get('low_risk_count', 0)} ({risk_summary.get('low_risk_pct', 0)}%)",
        f"Avg Churn Probability  : {risk_summary.get('avg_churn_probability_pct', 0)}%",
        "",
        "F. TOP FEATURE IMPORTANCE",
        "-" * 78,
        importance_df.head(10).to_string(index=False) if not importance_df.empty else "Not available.",
        "",
        "Note: Feature importance reflects predictive contribution in the trained model, not causal proof.",
        "",
        "G. RETENTION RECOMMENDATIONS (HIGH-RISK COHORT SUMMARY)",
        "-" * 78,
        group_recommendations_df.to_string(index=False)
        if not group_recommendations_df.empty
        else "No high-risk retention actions triggered.",
        "",
        "=" * 78,
    ]
    return "\n".join(lines)


def save_text_report(report_text: str, save_path: Union[str, Path]) -> Path:
    """Write the text report to disk."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_text, encoding="utf-8")
    return out


def _sanitize_pdf_text(text: str) -> str:
    """Replace non-Latin-1 characters so core Helvetica PDF fonts render without encoding errors."""
    return text.encode("latin-1", errors="replace").decode("latin-1")


def build_pdf_report_bytes(
    report_text: str,
    chart_paths: Optional[List[Union[str, Path]]] = None,
) -> Optional[bytes]:
    """
    Generate a clean multi-section PDF report from the text report and optional saved PNG charts.
    Returns PDF bytes if fpdf2 is installed, otherwise None.
    """
    if not FPDF_AVAILABLE or FPDF is None:
        return None

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, "AI Customer Churn Predictor - Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(
        0,
        6,
        "Data Alcott Systems | Task ID: AI-DS-006 | Student Code: DAS015103",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)
    pdf.set_text_color(20, 20, 20)

    for raw_line in report_text.splitlines():
        line = _sanitize_pdf_text(raw_line)
        pdf.set_x(pdf.l_margin)
        if line.startswith(("A. ", "B. ", "C. ", "D. ", "E. ", "F. ", "G. ")):
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(pdf.epw, 7, line, new_x="LMARGIN", new_y="NEXT")
        elif set(line.strip()) <= {"=", "-"} and line.strip():
            continue
        else:
            pdf.set_font("Courier", "", 7.2)
            pdf.multi_cell(pdf.epw, 4.2, line if line else " ", new_x="LMARGIN", new_y="NEXT")

    if chart_paths:
        existing = [Path(p) for p in chart_paths if Path(p).exists()]
        if existing:
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 13)
            pdf.cell(0, 8, "Visualizations Summary", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
            for img_path in existing:
                pdf.set_font("Helvetica", "B", 10)
                pdf.cell(0, 6, img_path.stem.replace("_", " ").title(), new_x="LMARGIN", new_y="NEXT")
                pdf.image(str(img_path), w=175)
                pdf.ln(4)

    output = pdf.output()
    return bytes(output)


def save_pdf_report(pdf_bytes: bytes, save_path: Union[str, Path]) -> Path:
    """Write PDF report bytes to disk."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pdf_bytes)
    return out
