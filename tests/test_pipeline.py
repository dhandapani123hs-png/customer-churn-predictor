"""
Comprehensive automated verification suite for AI Customer Churn Predictor.

Covers all 10 test scenarios specified in Section 16:
1. Normal customer dataset
2. Dataset containing missing values
3. Dataset containing duplicate records
4. Imbalanced churn dataset (train-only SMOTE verification)
5. Dataset with categorical features (including unknown test/prediction categories)
6. Dataset with numerical features (including invalid negative values & numeric strings)
7. Dataset with a missing churn column
8. Invalid CSV file
9. Empty dataset
10. New customer prediction input (single & batch)
"""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from modules.churn_prediction import (
    PredictionError,
    classify_risk,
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
from modules.feature_engineering import engineer_features
from modules.feature_importance import extract_feature_importance
from modules.model_evaluation import evaluate_models
from modules.model_training import (
    AVAILABLE_MODEL_NAMES,
    ModelTrainingError,
    load_model_artifact,
    save_model_artifact,
    train_models,
)
from modules.report_generator import build_pdf_report_bytes, build_text_report
from modules.retention_recommendations import (
    generate_customer_recommendations,
    summarize_group_recommendations,
)


class ChurnPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sample_df = generate_sample_dataset(n_customers=400, random_state=42)

    def test_01_normal_dataset_end_to_end(self) -> None:
        info = inspect_dataset(self.sample_df)
        self.assertEqual(info["total_customers"], 400)
        X_clean, prep_rep, cust_ids, y = clean_dataset(self.sample_df, is_training=True)
        self.assertIsNotNone(y)
        self.assertEqual(len(X_clean), len(y))
        self.assertNotIn("churn", X_clean.columns)
        self.assertNotIn("customer_id", X_clean.columns)

        bundle = train_models(
            X_clean=X_clean,
            y=y,
            customer_ids=cust_ids,
            selected_models=AVAILABLE_MODEL_NAMES,
            test_size=0.2,
            imbalance_strategy="SMOTE",
            random_state=42,
        )
        eval_res = evaluate_models(bundle.models, bundle.X_test_processed, bundle.y_test)
        comp_df = eval_res["comparison_df"]
        self.assertEqual(len(comp_df), len(AVAILABLE_MODEL_NAMES))
        for col in ("Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"):
            self.assertTrue((comp_df[col] >= 0.0).all() and (comp_df[col] <= 1.0).all())

        best_name = eval_res["best_model_name"]
        imp_df, _ = extract_feature_importance(
            bundle.models[best_name],
            best_name,
            bundle.feature_names,
            top_n=10,
        )
        self.assertGreater(len(imp_df), 0)

    def test_02_missing_values_dataset(self) -> None:
        df = self.sample_df.copy()
        df.loc[0:15, "monthly_charges"] = np.nan
        df.loc[5:20, "contract_type"] = np.nan
        df.loc[10:25, "total_charges"] = np.nan
        df.loc[30:32, "churn"] = np.nan  # Missing target rows should be dropped cleanly

        X_clean, prep_rep, cust_ids, y = clean_dataset(df, is_training=True)
        self.assertEqual(prep_rep["target_missing_dropped"], 3)
        self.assertGreater(len(prep_rep["missing_values_remaining_for_pipeline_imputation"]), 0)

        bundle = train_models(
            X_clean,
            y,
            customer_ids=cust_ids,
            selected_models=["Logistic Regression", "Random Forest"],
            imbalance_strategy="SMOTE",
        )
        self.assertFalse(np.isnan(bundle.X_train_processed).any())
        self.assertFalse(np.isnan(bundle.X_test_processed).any())

    def test_03_duplicate_records_dataset(self) -> None:
        df = pd.concat([self.sample_df, self.sample_df.iloc[:15]], ignore_index=True)
        info = inspect_dataset(df)
        self.assertEqual(info["duplicate_count"], 15)
        X_clean, prep_rep, _, y = clean_dataset(df, is_training=True)
        self.assertEqual(prep_rep["duplicates_removed"], 15)
        self.assertEqual(len(X_clean), 400)
        self.assertEqual(len(y), 400)

    def test_04_imbalanced_smote_train_only(self) -> None:
        X_clean, _, cust_ids, y = clean_dataset(self.sample_df, is_training=True)
        bundle = train_models(
            X_clean,
            y,
            customer_ids=cust_ids,
            selected_models=["Logistic Regression"],
            test_size=0.2,
            imbalance_strategy="SMOTE",
        )
        # Verify test set was NOT resampled
        self.assertEqual(len(bundle.y_test), 80)
        # Verify training set after SMOTE has balanced classes (50/50)
        unique, counts = np.unique(bundle.y_train_resampled, return_counts=True)
        self.assertEqual(len(unique), 2)
        self.assertEqual(counts[0], counts[1])
        self.assertTrue(bundle.imbalance_info["smote_applied"])

    def test_05_categorical_and_unknown_values(self) -> None:
        df = self.sample_df.copy()
        df.loc[0, "contract_type"] = "month to month"  # inconsistent token
        df.loc[1, "gender"] = "female"
        X_clean, _, cust_ids, y = clean_dataset(df, is_training=True)
        self.assertIn("Month-to-month", X_clean["contract_type"].values)
        self.assertIn("Female", X_clean["gender"].values)

        bundle = train_models(
            X_clean,
            y,
            customer_ids=cust_ids,
            selected_models=["Random Forest"],
        )
        # Predict on record with unseen category value
        unseen_customer = {
            "customer_id": "CUST-UNKNOWN-CAT",
            "age": 40,
            "gender": "Alien-Unseen",
            "tenure_months": 3,
            "monthly_charges": 95.0,
            "total_charges": 285.0,
            "contract_type": "Weekly-Custom",
            "payment_method": "Crypto",
            "internet_service": "Satellite",
            "tech_support": "No",
            "online_security": "No",
            "streaming_services": "Yes",
            "support_calls": 4,
            "satisfaction_score": 1,
            "late_payments": 3,
        }
        pred = predict_single_customer(
            unseen_customer,
            model=bundle.models["Random Forest"],
            preprocessor=bundle.preprocessor,
            expected_feature_columns=list(bundle.X_train_raw.columns),
        )
        self.assertIn(pred["risk_level"], {"Low Risk", "Medium Risk", "High Risk"})
        self.assertGreaterEqual(pred["churn_probability"], 0.0)
        self.assertLessEqual(pred["churn_probability"], 1.0)

    def test_06_numerical_cleanup_and_engineering(self) -> None:
        df = self.sample_df.copy()
        df["total_charges"] = df["total_charges"].astype(str)
        df.loc[0, "total_charges"] = " "  # blank string
        df.loc[1, "monthly_charges"] = -50.0  # invalid negative
        df.loc[2, "satisfaction_score"] = 99  # out-of-bounds satisfaction

        X_clean, prep_rep, _, _ = clean_dataset(df, is_training=True)
        self.assertIn("total_charges", prep_rep["coerced_numeric_columns"])
        self.assertTrue(pd.isna(X_clean.loc[1, "monthly_charges"]))
        self.assertEqual(X_clean.loc[2, "satisfaction_score"], 5)

        X_feat, created = engineer_features(X_clean)
        for expected_col in (
            "tenure_years",
            "avg_monthly_charge",
            "support_calls_per_month",
            "is_high_value",
            "is_new_customer",
            "has_multiple_services",
        ):
            self.assertIn(expected_col, created)
            self.assertIn(expected_col, X_feat.columns)

    def test_07_missing_churn_column_error(self) -> None:
        df_no_target = self.sample_df.drop(columns=["churn"])
        csv_bytes = df_no_target.to_csv(index=False).encode("utf-8")
        with self.assertRaises(TargetColumnMissingError):
            load_csv_dataset(io.BytesIO(csv_bytes), require_target=True, target_col="churn")

    def test_08_invalid_csv_file_error(self) -> None:
        with self.assertRaises(DataLoadError):
            load_csv_dataset("non_existent_path_12345.csv", require_target=True)

        bad_csv = b'col1,col2\n"unclosed quote,123\n456'
        with self.assertRaises(DataLoadError):
            load_csv_dataset(bad_csv, require_target=False)

    def test_09_empty_dataset_error(self) -> None:
        with self.assertRaises(DataLoadError):
            load_csv_dataset(b"", require_target=True)
        with self.assertRaises(DataLoadError):
            load_csv_dataset(b"customer_id,age,churn\n", require_target=True)
        with self.assertRaises(PreprocessingError):
            clean_dataset(pd.DataFrame(), is_training=True)

    def test_10_prediction_recommendations_and_reporting(self) -> None:
        X_clean, prep_rep, cust_ids, y = clean_dataset(self.sample_df, is_training=True)
        bundle = train_models(
            X_clean,
            y,
            customer_ids=cust_ids,
            selected_models=["Logistic Regression", "Random Forest"],
        )
        eval_res = evaluate_models(bundle.models, bundle.X_test_processed, bundle.y_test)
        best_name = eval_res["best_model_name"]

        high_risk_customer = {
            "customer_id": "CUST-TEST-HIGH",
            "age": 29,
            "gender": "Male",
            "tenure_months": 2,
            "monthly_charges": 105.0,
            "total_charges": 210.0,
            "contract_type": "Month-to-month",
            "payment_method": "Electronic check",
            "internet_service": "Fiber optic",
            "tech_support": "No",
            "online_security": "No",
            "streaming_services": "No",
            "support_calls": 5,
            "satisfaction_score": 1,
            "late_payments": 3,
        }
        res = predict_single_customer(
            high_risk_customer,
            model=bundle.models[best_name],
            preprocessor=bundle.preprocessor,
            expected_feature_columns=list(bundle.X_train_raw.columns),
        )
        self.assertGreaterEqual(len(res["recommendations"]), 5)
        self.assertEqual(classify_risk(0.39), "Low Risk")
        self.assertEqual(classify_risk(0.40), "Medium Risk")
        self.assertEqual(classify_risk(0.70), "High Risk")

        batch_no_target = self.sample_df.drop(columns=["churn"]).head(25)
        scored_df, summary = predict_batch(
            batch_no_target,
            model=bundle.models[best_name],
            preprocessor=bundle.preprocessor,
            expected_feature_columns=list(bundle.X_train_raw.columns),
        )
        self.assertEqual(len(scored_df), 25)
        self.assertEqual(summary["total_customers"], 25)

        imp_df, _ = extract_feature_importance(bundle.models[best_name], best_name, bundle.feature_names)
        group_recs = summarize_group_recommendations(scored_df, risk_filter="All")
        txt_report = build_text_report(
            dataset_name="sample_test.csv",
            dataset_info=inspect_dataset(self.sample_df),
            preprocessing_report=prep_rep,
            engineered_features=bundle.engineered_features,
            imbalance_info=bundle.imbalance_info,
            evaluation_results=eval_res,
            risk_summary=summary,
            importance_df=imp_df,
            group_recommendations_df=group_recs,
        )
        self.assertIn("A. DATASET OVERVIEW", txt_report)
        self.assertIn("G. RETENTION RECOMMENDATIONS", txt_report)

        pdf_bytes = build_pdf_report_bytes(txt_report)
        if pdf_bytes is not None:
            self.assertTrue(pdf_bytes.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
