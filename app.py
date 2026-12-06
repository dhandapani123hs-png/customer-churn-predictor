"""
AI Customer Churn Predictor - Interactive Streamlit Dashboard
Task ID: AI-DS-006 | Student Code: DAS015103 | Company: Data Alcott Systems
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.churn_prediction import (
    PredictionError,
    predict_batch,
    predict_single_customer,
)
from modules.data_loader import (
    DataLoadError,
    TargetColumnMissingError,
    generate_sample_dataset,
    inspect_dataset,
    load_csv_dataset,
)
from modules.data_preprocessing import PreprocessingError, clean_dataset
from modules.feature_engineering import (
    ENGINEERED_FEATURE_DESCRIPTIONS,
    engineer_features,
)
from modules.feature_importance import (
    SHAP_AVAILABLE,
    compute_shap_summary,
    explain_top_features,
    extract_feature_importance,
    plot_feature_importance,
)
from modules.model_evaluation import (
    evaluate_models,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_precision_recall_comparison,
    plot_roc_curves,
)
from modules.model_training import (
    AVAILABLE_MODEL_NAMES,
    ModelTrainingError,
    save_model_artifact,
    train_models,
)
from modules.report_generator import (
    FPDF_AVAILABLE,
    build_pdf_report_bytes,
    build_text_report,
    save_pdf_report,
    save_text_report,
)
from modules.retention_recommendations import (
    generate_customer_recommendations,
    summarize_group_recommendations,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sample_customers.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
CHARTS_DIR = BASE_DIR / "outputs" / "charts"
PREDICTIONS_DIR = BASE_DIR / "outputs" / "predictions"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"

st.set_page_config(
    page_title="AI Customer Churn Predictor | DAS015103",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #ffffff;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.85rem;
        color: #ffffff;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.95rem;
    }
    .risk-badge-high {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-weight: 700;
        display: inline-block;
    }
    .risk-badge-medium {
        background-color: #fef3c7;
        color: #92400e;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-weight: 700;
        display: inline-block;
    }
    .risk-badge-low {
        background-color: #dcfce7;
        color: #166534;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-weight: 700;
        display: inline-block;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _ensure_directories() -> None:
    for d in (DATA_PATH.parent, MODEL_PATH.parent, CHARTS_DIR, PREDICTIONS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _reset_pipeline_state() -> None:
    for key in (
        "training_bundle",
        "evaluation_results",
        "scored_df",
        "risk_summary",
        "preprocessing_report",
        "X_clean",
        "y_target",
        "customer_ids",
        "chart_paths",
    ):
        st.session_state.pop(key, None)


def _run_full_pipeline(
    df: pd.DataFrame,
    selected_models: List[str],
    imbalance_strategy: str,
    test_size: float,
    low_thresh: float,
    high_thresh: float,
    show_progress: bool = False,
) -> bool:
    """Execute cleaning, training, evaluation, saving artifacts, and scoring."""
    try:
        X_clean, prep_report, customer_ids, y = clean_dataset(df, target_col="churn", is_training=True)
    except PreprocessingError as exc:
        st.error(f"Data Preprocessing Error: {exc}")
        return False

    progress_bar = st.progress(0.0) if show_progress else None
    status_text = st.empty() if show_progress else None

    def _on_progress(model_name: str, idx: int, total: int) -> None:
        if progress_bar is not None and status_text is not None:
            status_text.info(f"Training model {idx}/{total}: **{model_name}**...")
            progress_bar.progress(idx / total)

    try:
        bundle = train_models(
            X_clean=X_clean,
            y=y,
            customer_ids=customer_ids,
            selected_models=selected_models,
            test_size=test_size,
            imbalance_strategy=imbalance_strategy,
            random_state=42,
            progress_callback=_on_progress if show_progress else None,
        )
        eval_res = evaluate_models(bundle.models, bundle.X_test_processed, bundle.y_test)
        best_model_name = eval_res["best_model_name"]

        save_model_artifact(
            bundle=bundle,
            best_model_name=best_model_name,
            evaluation_df=eval_res["comparison_df"],
            save_path=MODEL_PATH,
        )

        # Save core visual charts
        comp_path = CHARTS_DIR / "model_comparison.png"
        pr_path = CHARTS_DIR / "precision_recall_comparison.png"
        roc_path = CHARTS_DIR / "roc_curves.png"
        cm_path = CHARTS_DIR / "confusion_matrix_best.png"
        fi_path = CHARTS_DIR / "feature_importance_best.png"

        fig_comp = plot_model_comparison(eval_res["comparison_df"], save_path=comp_path)
        plt.close(fig_comp)
        fig_pr = plot_precision_recall_comparison(eval_res["comparison_df"], save_path=pr_path)
        plt.close(fig_pr)
        fig_roc = plot_roc_curves(eval_res, save_path=roc_path)
        plt.close(fig_roc)
        fig_cm = plot_confusion_matrix(
            eval_res["model_details"][best_model_name]["confusion_matrix"],
            best_model_name,
            save_path=cm_path,
        )
        plt.close(fig_cm)

        try:
            imp_df, _ = extract_feature_importance(
                bundle.models[best_model_name],
                best_model_name,
                bundle.feature_names,
                top_n=10,
            )
            fig_fi = plot_feature_importance(imp_df, best_model_name, save_path=fi_path)
            plt.close(fig_fi)
        except Exception:
            fi_path = None

        scored_df, risk_summary = predict_batch(
            df=df,
            model=bundle.models[best_model_name],
            preprocessor=bundle.preprocessor,
            expected_feature_columns=list(bundle.X_train_raw.columns),
            low_threshold=low_thresh,
            high_threshold=high_thresh,
        )
        scored_df.to_csv(PREDICTIONS_DIR / "all_customer_predictions.csv", index=False)

        if progress_bar is not None and status_text is not None:
            progress_bar.progress(1.0)
            status_text.success(f"Training complete! Best model: **{best_model_name}**")

        st.session_state["X_clean"] = X_clean
        st.session_state["y_target"] = y
        st.session_state["customer_ids"] = customer_ids
        st.session_state["preprocessing_report"] = prep_report
        st.session_state["training_bundle"] = bundle
        st.session_state["evaluation_results"] = eval_res
        st.session_state["scored_df"] = scored_df
        st.session_state["risk_summary"] = risk_summary
        st.session_state["chart_paths"] = {
            "model_comparison": comp_path,
            "precision_recall": pr_path,
            "roc_curves": roc_path,
            "confusion_matrix": cm_path,
            "feature_importance": fi_path,
        }
        return True
    except (ModelTrainingError, PredictionError, Exception) as exc:
        if status_text is not None:
            status_text.empty()
        st.error(f"Pipeline Execution Error: {exc}")
        return False


def _rescore_with_current_thresholds(low_thresh: float, high_thresh: float) -> None:
    """Recompute risk labels quickly when the user changes risk thresholds in the sidebar."""
    if "training_bundle" not in st.session_state or "raw_df" not in st.session_state:
        return
    bundle = st.session_state["training_bundle"]
    eval_res = st.session_state["evaluation_results"]
    best_model_name = eval_res["best_model_name"]
    scored_df, risk_summary = predict_batch(
        df=st.session_state["raw_df"],
        model=bundle.models[best_model_name],
        preprocessor=bundle.preprocessor,
        expected_feature_columns=list(bundle.X_train_raw.columns),
        low_threshold=low_thresh,
        high_threshold=high_thresh,
    )
    st.session_state["scored_df"] = scored_df
    st.session_state["risk_summary"] = risk_summary


def _load_initial_sample_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        try:
            return load_csv_dataset(DATA_PATH, require_target=True, target_col="churn")
        except Exception:
            pass
    return generate_sample_dataset(n_customers=1200, random_state=42, save_path=DATA_PATH)


def _render_risk_badge(risk_level: str) -> str:
    if risk_level == "High Risk":
        return '<span class="risk-badge-high">High Risk</span>'
    if risk_level == "Medium Risk":
        return '<span class="risk-badge-medium">Medium Risk</span>'
    return '<span class="risk-badge-low">Low Risk</span>'


def main() -> None:
    _ensure_directories()

    st.markdown(
        """
        <div class="main-header">
            <h1>AI Customer Churn Predictor</h1>
            <p>Data Alcott Systems &bull; Task ID: AI-DS-006 &bull; Student Code: DAS015103 &bull; End-to-End Classification & Retention Analytics</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Configuration
    st.sidebar.title("Control Panel")
    page = st.sidebar.radio(
        "Navigate",
        [
            "Home",
            "Dataset Analysis",
            "Feature Engineering",
            "Model Training",
            "Churn Prediction",
            "At-Risk Customers",
            "Feature Importance",
            "Reports",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("1. Dataset Source")
    data_source = st.sidebar.radio(
        "Choose input source",
        ["Sample Customer Dataset", "Upload Custom CSV"],
    )

    if "raw_df" not in st.session_state:
        st.session_state["raw_df"] = _load_initial_sample_data()
        st.session_state["dataset_name"] = "sample_customers.csv"
        st.session_state["dataset_info"] = inspect_dataset(st.session_state["raw_df"])

    if data_source == "Sample Customer Dataset":
        if st.session_state.get("dataset_name") != "sample_customers.csv":
            df_sample = _load_initial_sample_data()
            st.session_state["raw_df"] = df_sample
            st.session_state["dataset_name"] = "sample_customers.csv"
            st.session_state["dataset_info"] = inspect_dataset(df_sample)
            _reset_pipeline_state()
        if st.sidebar.button("Regenerate Sample Dataset (1,200 rows)"):
            df_sample = generate_sample_dataset(n_customers=1200, random_state=42, save_path=DATA_PATH)
            st.session_state["raw_df"] = df_sample
            st.session_state["dataset_name"] = "sample_customers.csv"
            st.session_state["dataset_info"] = inspect_dataset(df_sample)
            _reset_pipeline_state()
            st.rerun()
    else:
        uploaded_file = st.sidebar.file_uploader("Upload Customer CSV (must contain 'churn')", type=["csv"])
        if uploaded_file is not None:
            file_sig = f"{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state.get("uploaded_sig") != file_sig:
                try:
                    df_up = load_csv_dataset(uploaded_file, require_target=True, target_col="churn")
                    st.session_state["raw_df"] = df_up
                    st.session_state["dataset_name"] = uploaded_file.name
                    st.session_state["dataset_info"] = inspect_dataset(df_up)
                    st.session_state["uploaded_sig"] = file_sig
                    _reset_pipeline_state()
                    st.sidebar.success(f"Loaded `{uploaded_file.name}` ({len(df_up):,} rows)")
                except TargetColumnMissingError as exc:
                    st.sidebar.error(f"Missing Target Column: {exc}")
                except DataLoadError as exc:
                    st.sidebar.error(f"Invalid CSV Upload: {exc}")
                except Exception as exc:
                    st.sidebar.error(f"Unexpected Error Loading File: {exc}")

    st.sidebar.markdown("---")
    st.sidebar.subheader("2. Risk Classification Thresholds")
    low_pct = st.sidebar.slider("Medium Risk Threshold (%)", min_value=15, max_value=60, value=40, step=5)
    high_pct = st.sidebar.slider(
        "High Risk Threshold (%)",
        min_value=max(low_pct + 5, 50),
        max_value=95,
        value=max(70, low_pct + 10),
        step=5,
    )
    low_thresh = low_pct / 100.0
    high_thresh = high_pct / 100.0

    # Track threshold changes to update risk classifications dynamically
    if st.session_state.get("last_thresholds") != (low_thresh, high_thresh):
        st.session_state["last_thresholds"] = (low_thresh, high_thresh)
        if "training_bundle" in st.session_state:
            _rescore_with_current_thresholds(low_thresh, high_thresh)

    # Auto-train initial models once so dashboard pages work immediately out-of-the-box
    if "training_bundle" not in st.session_state:
        _run_full_pipeline(
            df=st.session_state["raw_df"],
            selected_models=AVAILABLE_MODEL_NAMES,
            imbalance_strategy="SMOTE",
            test_size=0.20,
            low_thresh=low_thresh,
            high_thresh=high_thresh,
            show_progress=False,
        )

    raw_df: pd.DataFrame = st.session_state["raw_df"]
    dataset_name: str = st.session_state["dataset_name"]
    dataset_info: Dict[str, Any] = st.session_state["dataset_info"]
    bundle = st.session_state.get("training_bundle")
    eval_res = st.session_state.get("evaluation_results")
    scored_df = st.session_state.get("scored_df")
    risk_summary = st.session_state.get("risk_summary", {})
    prep_report = st.session_state.get("preprocessing_report", {})

    # ------------------------------------------------------------------
    # PAGE 1: HOME
    # ------------------------------------------------------------------
    if page == "Home":
        st.subheader("Executive Overview")
        st.write(
            "This application predicts customer attrition using leak-free preprocessing, "
            "domain feature engineering, SMOTE class-imbalance handling on training data, "
            "multi-model classification comparison, risk scoring, and rule-based retention strategies."
        )

        total_customers = dataset_info.get("total_customers", len(raw_df))
        overall_churn = bundle.imbalance_info["overall"]["churn_pct"] if bundle else 0.0
        high_risk_cnt = risk_summary.get("high_risk_count", 0)
        best_model_name = eval_res["best_model_name"] if eval_res else "Not Trained"
        best_auc = (
            float(
                eval_res["comparison_df"]
                .loc[eval_res["comparison_df"]["Model"] == best_model_name, "ROC-AUC"]
                .iloc[0]
            )
            if eval_res
            else 0.0
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Customers", f"{total_customers:,}")
        c2.metric("Overall Churn Rate", f"{overall_churn:.1f}%")
        c3.metric("High-Risk Customers", f"{high_risk_cnt:,}", f"{risk_summary.get('high_risk_pct', 0):.1f}% of base")
        c4.metric("Best Performing Model", best_model_name, f"ROC-AUC: {best_auc:.4f}")

        st.markdown("---")
        col_left, col_right = st.columns([1.15, 1])

        with col_left:
            st.markdown("#### Model Performance Leaderboard")
            if eval_res is not None:
                st.dataframe(eval_res["comparison_df"], use_container_width=True, hide_index=True)
                st.info(eval_res["selection_reason"])
            else:
                st.warning("Train models on the Model Training page to see evaluation metrics.")

        with col_right:
            st.markdown("#### Customer Risk Distribution")
            if scored_df is not None and not scored_df.empty:
                risk_counts = (
                    scored_df["risk_level"]
                    .value_counts()
                    .reindex(["High Risk", "Medium Risk", "Low Risk"], fill_value=0)
                    .reset_index()
                )
                risk_counts.columns = ["Risk Level", "Customers"]
                fig_risk = px.pie(
                    risk_counts,
                    names="Risk Level",
                    values="Customers",
                    color="Risk Level",
                    color_discrete_map={
                        "High Risk": "#ef4444",
                        "Medium Risk": "#f59e0b",
                        "Low Risk": "#22c55e",
                    },
                    hole=0.45,
                )
                fig_risk.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=320)
                st.plotly_chart(fig_risk, use_container_width=True)

        if scored_df is not None and not scored_df.empty:
            st.markdown("#### Top 5 Highest-Risk Customers Requiring Immediate Attention")
            cols_preview = [
                c
                for c in [
                    "customer_id",
                    "churn_probability_pct",
                    "risk_level",
                    "customer_segment",
                    "contract_type",
                    "tenure_months",
                    "monthly_charges",
                    "satisfaction_score",
                    "recommended_action",
                ]
                if c in scored_df.columns
            ]
            st.dataframe(scored_df[cols_preview].head(5), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # PAGE 2: DATASET ANALYSIS
    # ------------------------------------------------------------------
    elif page == "Dataset Analysis":
        st.subheader(f"Dataset Analysis: `{dataset_name}`")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Customers", f"{dataset_info['total_customers']:,}")
        m2.metric("Total Columns", f"{dataset_info['total_columns']}")
        m3.metric("Missing Values", f"{dataset_info['missing_values_total']:,}")
        m4.metric("Duplicate Records", f"{dataset_info['duplicate_count']:,}")

        st.markdown("#### Customer Records Preview (First 15 Rows)")
        st.dataframe(raw_df.head(15), use_container_width=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Column Schema & Missing Value Profile")
            st.dataframe(dataset_info["columns_info"], use_container_width=True, hide_index=True)

        with c_right:
            st.markdown("#### Target (`churn`) Class Distribution")
            td = dataset_info.get("target_distribution", {})
            if td and td.get("counts"):
                dist_df = pd.DataFrame(
                    {
                        "Churn Status": list(td["counts"].keys()),
                        "Count": list(td["counts"].values()),
                        "Percentage (%)": [td["percentages"][k] for k in td["counts"].keys()],
                    }
                )
                st.dataframe(dist_df, use_container_width=True, hide_index=True)
                fig_cd = px.bar(
                    dist_df,
                    x="Churn Status",
                    y="Count",
                    text="Percentage (%)",
                    color="Churn Status",
                    color_discrete_sequence=["#2563eb", "#dc2626"],
                )
                fig_cd.update_traces(texttemplate="%{text}%", textposition="outside")
                fig_cd.update_layout(height=300, showlegend=False, margin=dict(t=20, b=10))
                st.plotly_chart(fig_cd, use_container_width=True)

        st.markdown("#### Statistical Summary (Numerical Features)")
        if not dataset_info["numeric_summary"].empty:
            st.dataframe(dataset_info["numeric_summary"], use_container_width=True)
        else:
            st.info("No numeric columns detected.")

        st.markdown("#### Statistical Summary (Categorical Features)")
        if not dataset_info["categorical_summary"].empty:
            st.dataframe(dataset_info["categorical_summary"], use_container_width=True)

        if "contract_type" in raw_df.columns and "churn" in raw_df.columns:
            st.markdown("#### Churn Rate by Contract Type & Monthly Charges")
            col_a, col_b = st.columns(2)
            with col_a:
                fig_contract = px.histogram(
                    raw_df,
                    x="contract_type",
                    color="churn",
                    barmode="group",
                    title="Churn Distribution by Contract Type",
                    color_discrete_sequence=["#2563eb", "#ef4444"],
                )
                st.plotly_chart(fig_contract, use_container_width=True)
            with col_b:
                if "monthly_charges" in raw_df.columns:
                    fig_box = px.box(
                        raw_df,
                        x="churn",
                        y="monthly_charges",
                        color="churn",
                        title="Monthly Charges vs Churn Status",
                        color_discrete_sequence=["#2563eb", "#ef4444"],
                    )
                    st.plotly_chart(fig_box, use_container_width=True)

    # ------------------------------------------------------------------
    # PAGE 3: FEATURE ENGINEERING
    # ------------------------------------------------------------------
    elif page == "Feature Engineering":
        st.subheader("Data Cleaning, Feature Engineering & Class Imbalance Handling")

        X_clean = st.session_state.get("X_clean")
        if X_clean is None:
            X_clean, prep_report, _, _ = clean_dataset(raw_df, target_col="churn", is_training=True)
        X_feat, created_feats = engineer_features(X_clean)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Original Rows", prep_report.get("original_rows", len(raw_df)))
        c2.metric("Cleaned Rows", prep_report.get("cleaned_rows", len(X_clean)))
        c3.metric("Duplicates Removed", prep_report.get("duplicates_removed", 0))
        c4.metric("New Features Created", len(created_feats))

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Data Cleaning Summary")
            st.json(
                {
                    "id_columns_removed": prep_report.get("id_columns_removed", []),
                    "coerced_numeric_columns": prep_report.get("coerced_numeric_columns", []),
                    "invalid_numeric_fixed": prep_report.get("invalid_numeric_fixed", {}),
                    "categorical_standardized": prep_report.get("categorical_standardized", []),
                    "missing_values_handled_in_train_pipeline": prep_report.get(
                        "missing_values_remaining_for_pipeline_imputation", {}
                    ),
                }
            )
            st.markdown("#### Original Cleaned Features")
            st.write(list(X_clean.columns))

        with col2:
            st.markdown("#### Engineered Features")
            if created_feats:
                eng_table = pd.DataFrame(
                    [
                        {
                            "Feature": f,
                            "Description": ENGINEERED_FEATURE_DESCRIPTIONS.get(f, "Domain-engineered feature"),
                        }
                        for f in created_feats
                    ]
                )
                st.dataframe(eng_table, use_container_width=True, hide_index=True)
            else:
                st.info("No engineered features could be derived from the columns in this dataset.")

            st.markdown("#### Preview with Engineered Features")
            st.dataframe(X_feat.head(8), use_container_width=True)

        st.markdown("---")
        st.markdown("#### Categorical Encoding & Preprocessing Pipeline")
        if bundle is not None:
            e1, e2, e3 = st.columns(3)
            e1.metric("Numeric Features", len(bundle.numeric_columns))
            e2.metric("Categorical Features", len(bundle.categorical_columns))
            e3.metric("Total Encoded Features", len(bundle.feature_names))

            with st.expander("View All Encoded Model Input Columns"):
                st.write(bundle.feature_names)

            st.markdown("#### Class Imbalance Analysis (Train-Only SMOTE Verification)")
            imb = bundle.imbalance_info
            imb_table = pd.DataFrame(
                [
                    {
                        "Split / Stage": "Full Dataset",
                        "Total": imb["overall"]["total"],
                        "Retained (0)": imb["overall"]["non_churned"],
                        "Churned (1)": imb["overall"]["churned"],
                        "Churn (%)": imb["overall"]["churn_pct"],
                    },
                    {
                        "Split / Stage": "Train Split (Before Resampling)",
                        "Total": imb["train_before"]["total"],
                        "Retained (0)": imb["train_before"]["non_churned"],
                        "Churned (1)": imb["train_before"]["churned"],
                        "Churn (%)": imb["train_before"]["churn_pct"],
                    },
                    {
                        "Split / Stage": f"Train Split (After {imb['strategy']})",
                        "Total": imb["train_after"]["total"],
                        "Retained (0)": imb["train_after"]["non_churned"],
                        "Churned (1)": imb["train_after"]["churned"],
                        "Churn (%)": imb["train_after"]["churn_pct"],
                    },
                    {
                        "Split / Stage": "Held-Out Test Split (Never Resampled)",
                        "Total": imb["test"]["total"],
                        "Retained (0)": imb["test"]["non_churned"],
                        "Churned (1)": imb["test"]["churned"],
                        "Churn (%)": imb["test"]["churn_pct"],
                    },
                ]
            )
            st.dataframe(imb_table, use_container_width=True, hide_index=True)
            st.caption(f"Leakage Guard: {imb['smote_note']} Test split stays untouched for honest evaluation.")

    # ------------------------------------------------------------------
    # PAGE 4: MODEL TRAINING
    # ------------------------------------------------------------------
    elif page == "Model Training":
        st.subheader("Machine Learning Model Training & Evaluation")

        with st.form("training_config_form"):
            col1, col2, col3 = st.columns([2, 1.3, 1])
            with col1:
                selected_models = st.multiselect(
                    "Select Classification Algorithms",
                    options=AVAILABLE_MODEL_NAMES,
                    default=AVAILABLE_MODEL_NAMES,
                )
            with col2:
                imbalance_strategy = st.selectbox(
                    "Class Imbalance Handling",
                    options=["SMOTE", "Class Weights", "None"],
                    index=0,
                    help="SMOTE is applied strictly to the training split after stratified splitting.",
                )
            with col3:
                test_size = st.slider("Test Split Ratio", min_value=0.15, max_value=0.35, value=0.20, step=0.05)

            submitted = st.form_submit_button("Train & Evaluate Models", type="primary")

        if submitted:
            if not selected_models:
                st.error("Please select at least one classification model.")
            else:
                _run_full_pipeline(
                    df=raw_df,
                    selected_models=selected_models,
                    imbalance_strategy=imbalance_strategy,
                    test_size=test_size,
                    low_thresh=low_thresh,
                    high_thresh=high_thresh,
                    show_progress=True,
                )
                bundle = st.session_state.get("training_bundle")
                eval_res = st.session_state.get("evaluation_results")

        if eval_res is not None and bundle is not None:
            comp_df = eval_res["comparison_df"]
            best_name = eval_res["best_model_name"]
            st.success(f"**Best Model Selected:** {best_name} — {eval_res['selection_reason']}")

            st.markdown("#### Model Comparison Table (Actual Test Set Results)")
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            if bundle.training_errors:
                st.warning(f"Some models encountered issues: {bundle.training_errors}")

            v1, v2 = st.columns(2)
            with v1:
                fig_comp = plot_model_comparison(comp_df)
                st.pyplot(fig_comp, use_container_width=True)
                plt.close(fig_comp)
            with v2:
                fig_roc = plot_roc_curves(eval_res)
                st.pyplot(fig_roc, use_container_width=True)
                plt.close(fig_roc)

            v3, v4 = st.columns(2)
            with v3:
                inspect_model = st.selectbox(
                    "Inspect Confusion Matrix for Model",
                    options=comp_df["Model"].tolist(),
                    index=0,
                )
                details = eval_res["model_details"][inspect_model]
                cm_fig = plot_confusion_matrix(details["confusion_matrix"], inspect_model)
                st.pyplot(cm_fig, use_container_width=True)
                plt.close(cm_fig)
                st.caption(
                    f"TN: {details['tn']} | FP: {details['fp']} | FN: {details['fn']} | TP: {details['tp']}"
                )
            with v4:
                fig_pr = plot_precision_recall_comparison(comp_df)
                st.pyplot(fig_pr, use_container_width=True)
                plt.close(fig_pr)

    # ------------------------------------------------------------------
    # PAGE 5: CHURN PREDICTION
    # ------------------------------------------------------------------
    elif page == "Churn Prediction":
        st.subheader("Customer Churn Prediction")
        if bundle is None or eval_res is None:
            st.warning("Please train a model first on the Model Training page.")
            return

        model_choices = list(bundle.models.keys())
        best_idx = model_choices.index(eval_res["best_model_name"]) if eval_res["best_model_name"] in model_choices else 0
        chosen_model_name = st.selectbox("Prediction Model", options=model_choices, index=best_idx)
        chosen_model = bundle.models[chosen_model_name]

        tab_single, tab_batch = st.tabs(["Single Customer Prediction", "Batch CSV Prediction"])

        with tab_single:
            st.write("Enter customer details below to predict churn probability, risk tier, and retention actions.")
            with st.form("single_customer_form"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    cust_id = st.text_input("Customer ID", value="CUST-99001")
                    age = st.number_input("Age", min_value=18, max_value=100, value=34)
                    gender = st.selectbox("Gender", ["Male", "Female", "Non-Binary"])
                    tenure_months = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=4)
                    contract_type = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                with c2:
                    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=89.50, step=1.0)
                    total_charges = st.number_input(
                        "Total Charges ($)",
                        min_value=0.0,
                        max_value=50000.0,
                        value=float(round(monthly_charges * max(tenure_months, 1), 2)),
                        step=10.0,
                    )
                    payment_method = st.selectbox(
                        "Payment Method",
                        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
                    )
                    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
                    support_calls = st.number_input("Number of Support Calls", min_value=0, max_value=30, value=4)
                with c3:
                    tech_support = st.selectbox("Technical Support", ["No", "Yes", "No internet service"])
                    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
                    streaming_services = st.selectbox("Streaming Services", ["Yes", "No", "No internet service"])
                    satisfaction_score = st.slider("Customer Satisfaction Score (1-5)", min_value=1, max_value=5, value=2)
                    late_payments = st.number_input("Late Payments Count", min_value=0, max_value=20, value=2)

                predict_btn = st.form_submit_button("Predict Customer Churn", type="primary")

            if predict_btn:
                customer_input = {
                    "customer_id": cust_id,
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
                }
                try:
                    res = predict_single_customer(
                        customer_data=customer_input,
                        model=chosen_model,
                        preprocessor=bundle.preprocessor,
                        expected_feature_columns=list(bundle.X_train_raw.columns),
                        low_threshold=low_thresh,
                        high_threshold=high_thresh,
                    )
                    st.markdown("---")
                    st.markdown("#### Customer Prediction Result")
                    r1, r2, r3, r4 = st.columns(4)
                    r1.metric("Customer ID", res["customer_id"])
                    r2.metric("Churn Prediction", res["churn_prediction"])
                    r3.metric("Churn Probability", f"{res['churn_probability_pct']:.1f}%")
                    with r4:
                        st.markdown("**Risk Level**")
                        st.markdown(_render_risk_badge(res["risk_level"]), unsafe_allow_html=True)
                        st.caption(f"Segment: {res['customer_segment']}")

                    st.markdown("#### Recommended Retention Actions")
                    recs_df = pd.DataFrame(res["recommendations"])[
                        ["priority", "rule", "action", "reason"]
                    ].rename(
                        columns={
                            "priority": "Priority",
                            "rule": "Triggered Factor",
                            "action": "Suggested Action",
                            "reason": "Reason",
                        }
                    )
                    st.dataframe(recs_df, use_container_width=True, hide_index=True)
                except PredictionError as exc:
                    st.error(f"Prediction Error: {exc}")

        with tab_batch:
            st.write("Upload a CSV file of customer records (with or without `churn`) to run batch scoring.")
            batch_file = st.file_uploader("Upload Batch CSV for Scoring", type=["csv"], key="batch_pred_uploader")
            if batch_file is not None:
                try:
                    batch_raw = load_csv_dataset(batch_file, require_target=False)
                    batch_res, batch_sum = predict_batch(
                        df=batch_raw,
                        model=chosen_model,
                        preprocessor=bundle.preprocessor,
                        expected_feature_columns=list(bundle.X_train_raw.columns),
                        low_threshold=low_thresh,
                        high_threshold=high_thresh,
                    )
                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("Scored Customers", f"{batch_sum['total_customers']:,}")
                    b2.metric("High Risk", f"{batch_sum['high_risk_count']:,}", f"{batch_sum['high_risk_pct']}%")
                    b3.metric("Medium Risk", f"{batch_sum['medium_risk_count']:,}", f"{batch_sum['medium_risk_pct']}%")
                    b4.metric("Low Risk", f"{batch_sum['low_risk_count']:,}", f"{batch_sum['low_risk_pct']}%")

                    st.dataframe(batch_res.head(50), use_container_width=True, hide_index=True)
                    csv_bytes = batch_res.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download Batch Prediction Results (CSV)",
                        data=csv_bytes,
                        file_name="batch_churn_predictions.csv",
                        mime="text/csv",
                    )
                except (DataLoadError, PreprocessingError, PredictionError) as exc:
                    st.error(f"Batch Prediction Error: {exc}")

    # ------------------------------------------------------------------
    # PAGE 6: AT-RISK CUSTOMERS
    # ------------------------------------------------------------------
    elif page == "At-Risk Customers":
        st.subheader("At-Risk Customer Identification & Retention Campaigns")
        if scored_df is None or scored_df.empty:
            st.warning("No scored customer predictions available yet.")
            return

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("High Risk", f"{risk_summary['high_risk_count']:,}", f"{risk_summary['high_risk_pct']}%")
        m2.metric("Medium Risk", f"{risk_summary['medium_risk_count']:,}", f"{risk_summary['medium_risk_pct']}%")
        m3.metric("Low Risk", f"{risk_summary['low_risk_count']:,}", f"{risk_summary['low_risk_pct']}%")
        m4.metric("Avg Churn Prob", f"{risk_summary['avg_churn_probability_pct']}%")

        f1, f2, f3 = st.columns(3)
        with f1:
            risk_filter = st.selectbox(
                "Filter by Risk Level",
                options=["High Risk", "Medium Risk", "Low Risk", "All"],
                index=0,
            )
        with f2:
            seg_options = ["All"] + sorted(scored_df["customer_segment"].unique().tolist())
            seg_filter = st.selectbox("Filter by Customer Segment", options=seg_options)
        with f3:
            search_id = st.text_input("Search Customer ID", value="")

        filtered = scored_df.copy()
        if risk_filter != "All":
            filtered = filtered[filtered["risk_level"] == risk_filter]
        if seg_filter != "All":
            filtered = filtered[filtered["customer_segment"] == seg_filter]
        if search_id.strip():
            filtered = filtered[
                filtered["customer_id"].astype(str).str.contains(search_id.strip(), case=False, na=False)
            ]

        filtered = filtered.sort_values(by="churn_probability", ascending=False).reset_index(drop=True)

        st.markdown(f"#### Showing {len(filtered):,} Matching Customers (Sorted by Churn Probability Descending)")
        display_cols = [
            c
            for c in [
                "customer_id",
                "churn_probability_pct",
                "risk_level",
                "churn_prediction",
                "actual_churn",
                "customer_segment",
                "contract_type",
                "tenure_months",
                "monthly_charges",
                "support_calls",
                "satisfaction_score",
                "late_payments",
                "recommended_action",
            ]
            if c in filtered.columns
        ]
        st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

        at_risk_csv = filtered.to_csv(index=False).encode("utf-8")
        filtered.to_csv(PREDICTIONS_DIR / "at_risk_customers.csv", index=False)
        st.download_button(
            label="Download Filtered At-Risk Customer List (CSV)",
            data=at_risk_csv,
            file_name=f"at_risk_customers_{risk_filter.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )

        st.markdown("---")
        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            st.markdown("#### Risk Category Breakdown")
            rc_df = pd.DataFrame(
                {
                    "Risk Level": ["High Risk", "Medium Risk", "Low Risk"],
                    "Count": [
                        risk_summary["high_risk_count"],
                        risk_summary["medium_risk_count"],
                        risk_summary["low_risk_count"],
                    ],
                }
            )
            fig_r = px.bar(
                rc_df,
                x="Risk Level",
                y="Count",
                color="Risk Level",
                color_discrete_map={
                    "High Risk": "#ef4444",
                    "Medium Risk": "#f59e0b",
                    "Low Risk": "#22c55e",
                },
            )
            fig_r.update_layout(showlegend=False, height=320)
            st.plotly_chart(fig_r, use_container_width=True)

        with c_chart2:
            st.markdown("#### Customer Segmentation Breakdown")
            seg_df = scored_df["customer_segment"].value_counts().reset_index()
            seg_df.columns = ["Segment", "Customers"]
            fig_seg = px.bar(seg_df, x="Customers", y="Segment", orientation="h", color="Customers")
            fig_seg.update_layout(height=320, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_seg, use_container_width=True)

        st.markdown(f"#### Group Retention Recommendations ({risk_filter})")
        group_recs = summarize_group_recommendations(scored_df, risk_filter=risk_filter)
        st.dataframe(group_recs, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # PAGE 7: FEATURE IMPORTANCE
    # ------------------------------------------------------------------
    elif page == "Feature Importance":
        st.subheader("Feature Importance & Model Explainability")
        if bundle is None or eval_res is None:
            st.warning("Train models first to inspect feature importance.")
            return

        model_names = list(bundle.models.keys())
        best_idx = model_names.index(eval_res["best_model_name"]) if eval_res["best_model_name"] in model_names else 0
        chosen_name = st.selectbox("Select Model to Explain", options=model_names, index=best_idx)
        chosen_model = bundle.models[chosen_name]

        try:
            imp_df, method_desc = extract_feature_importance(
                chosen_model,
                chosen_name,
                bundle.feature_names,
                top_n=10,
            )
            st.caption(method_desc)

            col_l, col_r = st.columns([1.2, 1])
            with col_l:
                fig_fi = plot_feature_importance(imp_df, chosen_name)
                st.pyplot(fig_fi, use_container_width=True)
                buf = io.BytesIO()
                fig_fi.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                plt.close(fig_fi)
                st.download_button(
                    label="Download Feature Importance Chart (PNG)",
                    data=buf.getvalue(),
                    file_name=f"feature_importance_{chosen_name.lower().replace(' ', '_')}.png",
                    mime="image/png",
                )
            with col_r:
                st.markdown("#### Top 10 Important Features")
                st.dataframe(imp_df, use_container_width=True, hide_index=True)

            st.markdown("#### Key Factor Insights (Predictive vs Causal Distinction)")
            for line in explain_top_features(imp_df, chosen_name):
                if line.startswith("Important Note:"):
                    st.warning(line)
                else:
                    st.markdown(f"- {line}")

            if SHAP_AVAILABLE:
                with st.expander("SHAP Global Feature Attribution (Bonus Explainability)"):
                    if st.button("Compute SHAP Global Summary"):
                        shap_df = compute_shap_summary(
                            chosen_model,
                            chosen_name,
                            bundle.X_test_processed,
                            bundle.feature_names,
                        )
                        if shap_df is not None and not shap_df.empty:
                            st.dataframe(shap_df, use_container_width=True, hide_index=True)
                        else:
                            st.info("SHAP summary could not be computed for this model configuration.")
                    else:
                        st.caption("Click 'Compute SHAP Global Summary' to run SHAP attribution on the test sample.")
        except Exception as exc:
            st.error(f"Could not extract feature importance: {exc}")

    # ------------------------------------------------------------------
    # PAGE 8: REPORTS
    # ------------------------------------------------------------------
    elif page == "Reports":
        st.subheader("Comprehensive Churn Prediction Report & Exports")
        if bundle is None or eval_res is None or scored_df is None:
            st.warning("Run model training before generating reports.")
            return

        best_name = eval_res["best_model_name"]
        try:
            imp_df, _ = extract_feature_importance(
                bundle.models[best_name],
                best_name,
                bundle.feature_names,
                top_n=10,
            )
        except Exception:
            imp_df = pd.DataFrame()

        group_recs_df = summarize_group_recommendations(scored_df, risk_filter="High Risk")

        report_text = build_text_report(
            dataset_name=dataset_name,
            dataset_info=dataset_info,
            preprocessing_report=prep_report,
            engineered_features=bundle.engineered_features,
            imbalance_info=bundle.imbalance_info,
            evaluation_results=eval_res,
            risk_summary=risk_summary,
            importance_df=imp_df,
            group_recommendations_df=group_recs_df,
        )
        save_text_report(report_text, REPORTS_DIR / "churn_prediction_report.txt")

        chart_paths_dict = st.session_state.get("chart_paths", {})
        chart_list = [p for p in chart_paths_dict.values() if p is not None and Path(p).exists()]

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.download_button(
                "Download All Predictions (CSV)",
                data=scored_df.to_csv(index=False).encode("utf-8"),
                file_name="customer_churn_predictions.csv",
                mime="text/csv",
            )
        with d2:
            high_med_df = scored_df[scored_df["risk_level"].isin(["High Risk", "Medium Risk"])]
            st.download_button(
                "Download At-Risk List (CSV)",
                data=high_med_df.to_csv(index=False).encode("utf-8"),
                file_name="at_risk_customers.csv",
                mime="text/csv",
            )
        with d3:
            st.download_button(
                "Download Report (TXT)",
                data=report_text.encode("utf-8"),
                file_name="churn_prediction_report.txt",
                mime="text/plain",
            )
        with d4:
            if FPDF_AVAILABLE:
                pdf_bytes = build_pdf_report_bytes(report_text, chart_paths=chart_list)
                if pdf_bytes:
                    save_pdf_report(pdf_bytes, REPORTS_DIR / "churn_prediction_report.pdf")
                    st.download_button(
                        "Download Report (PDF)",
                        data=pdf_bytes,
                        file_name="churn_prediction_report.pdf",
                        mime="application/pdf",
                    )

        st.markdown("#### Download Generated Charts (PNG)")
        if chart_list:
            chart_cols = st.columns(len(chart_list))
            for idx, cpath in enumerate(chart_list):
                with chart_cols[idx]:
                    cpath_obj = Path(cpath)
                    st.download_button(
                        label=cpath_obj.stem.replace("_", " ").title(),
                        data=cpath_obj.read_bytes(),
                        file_name=cpath_obj.name,
                        mime="image/png",
                    )

        st.markdown("---")
        st.markdown("#### Report Preview")
        st.code(report_text, language="text")


if __name__ == "__main__":
    main()
