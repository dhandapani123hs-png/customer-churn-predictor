# AI Customer Churn Predictor

**Internship Task:** AI-DS-006  
**Student Code:** DAS015103  
**Company:** Data Alcott Systems  
**Domain:** Data Science & Analytics – Classification  

---

## 1. Project Overview

The **AI Customer Churn Predictor** is an end-to-end machine learning classification and retention analytics system built with Python and Streamlit. It analyzes customer demographics, billing, service adoption, and support interaction data to predict churn probability, segment customers into actionable risk tiers (**Low**, **Medium**, **High**), identify key churn drivers, and generate prioritized retention recommendations.

Users can explore the built-in 1,200-customer sample dataset or upload any custom CSV dataset, train and compare multiple classification algorithms with leak-free preprocessing and SMOTE class balancing, score single or batch customer records, and download CSV predictions, PNG charts, TXT summaries, and PDF reports.

---

## 2. Internship Task Details

| Field | Value |
|---|---|
| **Task ID** | AI-DS-006 |
| **Student Code** | DAS015103 |
| **Company** | Data Alcott Systems |
| **Domain** | Data Science & Analytics – Classification |
| **Submission Title Format** | `AI Customer Churn Predictor - DAS015103` |

---

## 3. Objectives

- Load, validate, and explore customer CSV datasets (or generate realistic sample data).
- Clean data (remove duplicates, coerce numeric strings, fix invalid values, exclude ID columns, standardize categorical tokens) without leaking test statistics.
- Engineer domain-driven features (`tenure_years`, `avg_monthly_charge`, `support_calls_per_month`, `is_high_value`, `is_new_customer`, `has_multiple_services`).
- Handle class imbalance using stratified splitting and **train-only SMOTE** (or class weights).
- Train and compare multiple classification algorithms: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost.
- Select the best model objectively on the held-out test set using **ROC-AUC** alongside Recall and F1-score.
- Predict customer churn probability, assign customizable risk levels, segment customers, and generate rule-based retention actions.
- Export downloadable prediction CSVs, at-risk customer lists, PNG charts, TXT reports, and PDF reports.

---

## 4. Technologies Used

- **Language:** Python 3.12
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, Imbalanced-learn (SMOTE), XGBoost, Joblib
- **Explainability:** SHAP (optional global attribution), Scikit-learn Feature Importances & Coefficients
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Dashboard UI:** Streamlit
- **Reporting:** Built-in TXT generator & `fpdf2` PDF export
- **IDE & Version Control:** Visual Studio Code, Python Virtual Environment (`venv`), Git & GitHub

---

## 5. Features

### Core Features
- Custom CSV dataset upload with schema & target (`churn`) validation
- Realistic 1,200-row sample customer dataset generator (`data/sample_customers.csv`)
- Exploratory dataset analysis (missing values, duplicates, data types, statistical summaries, target distribution)
- Leak-free preprocessing and domain feature engineering
- Train-only SMOTE resampling and class-weight alternatives
- 5-model training & comparison (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost)
- Single-customer & batch churn probability prediction
- Customizable Low / Medium / High risk thresholds (default `<40%`, `40%–69%`, `>=70%`)
- At-risk customer filtering, sorting by probability descending, and CSV export
- Rule-based retention recommendation engine (7 domain rules with priority, action, and rationale)
- Feature importance analysis distinguishing predictive contribution from causal claims

### Bonus Features
- Interactive 8-page Streamlit dashboard
- XGBoost classification model & SHAP global attribution
- Customer segmentation (`High-Value At-Risk`, `New & Vulnerable`, `Price-Sensitive Watchlist`, `Loyal High-Value`, `Stable Core`, etc.)
- Confusion Matrix, ROC Curve, Model Comparison, and Precision/Recall PNG exports
- Automated TXT & PDF executive report generation

---

## 6. Project Folder Structure

```text
AI-Customer-Churn-Predictor/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
│
├── data/
│   └── sample_customers.csv
│
├── models/
│   └── best_model.pkl
│
├── modules/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── churn_prediction.py
│   ├── feature_importance.py
│   ├── retention_recommendations.py
│   └── report_generator.py
│
├── outputs/
│   ├── predictions/
│   │   ├── all_customer_predictions.csv
│   │   └── at_risk_customers.csv
│   ├── charts/
│   │   ├── model_comparison.png
│   │   ├── precision_recall_comparison.png
│   │   ├── roc_curves.png
│   │   ├── confusion_matrix_best.png
│   │   └── feature_importance_best.png
│   └── reports/
│       ├── churn_prediction_report.txt
│       └── churn_prediction_report.pdf
│
├── tests/
│   └── test_pipeline.py
│
└── screenshots/
```

---

## 7. Installation Instructions (Windows & VS Code)

1. Open the project folder in **Visual Studio Code**.
2. Open a PowerShell terminal (`Ctrl + ~`) and create a virtual environment:
   ```powershell
   py -3.12 -m venv venv
   ```
3. Activate the virtual environment:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once.)*
4. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```

---

## 8. Execution Instructions

### Run the Interactive Streamlit Dashboard
```powershell
python -m streamlit run app.py
```
The dashboard will launch automatically in your browser (typically at `http://localhost:8501`).

### Run the Automated Test Suite (10 Test Scenarios)
```powershell
.\venv\Scripts\python.exe -m unittest tests/test_pipeline.py -v
```

---

## 9. Model Evaluation Results (Sample Dataset: 1,200 Customers)

- **Class Distribution (Full Dataset):** 406 churned (33.83%), 794 retained (66.17%)
- **Stratified Split:** 960 training records / 240 held-out test records
- **SMOTE Resampling (Train Split Only):** 960 -> 1,270 training records (635 churned / 635 retained; test split remained untouched at 240 records)

Actual observed evaluation metrics on the 240-customer held-out test set:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.7708** | **0.6413** | **0.7284** | **0.6821** | **0.8303** |
| Random Forest | 0.7875 | 0.7206 | 0.6049 | 0.6577 | 0.8254 |
| XGBoost | 0.7625 | 0.7069 | 0.5062 | 0.5899 | 0.8160 |
| Gradient Boosting | 0.7500 | 0.6567 | 0.5432 | 0.5946 | 0.7917 |
| Decision Tree | 0.7042 | 0.5625 | 0.5556 | 0.5590 | 0.7380 |

- **Selected Best Model:** `Logistic Regression` (highest ROC-AUC `0.8303`, Recall `0.7284`, F1-score `0.6821`)
- **Confusion Matrix (Logistic Regression on Test Set):** `TN = 126`, `FP = 33`, `FN = 22`, `TP = 59`

---

## 10. Sample Prediction Output

Scoring a sample high-risk customer profile (`CUST-10001`: 3 months tenure, Month-to-month contract, Fiber optic, \$94.50/month, 4 support calls, satisfaction score 2, 2 late payments):

- **Customer ID:** `CUST-10001`
- **Churn Prediction:** `Yes`
- **Churn Probability:** `98.1%`
- **Risk Level:** `High Risk`
- **Customer Segment:** `High-Value At-Risk`
- **Triggered Retention Actions (7 rules):**
  1. *(High)* **Month-to-Month Contract:** Offer an annual contract discount.
  2. *(High)* **New Customers:** Assign a dedicated account manager.
  3. *(High)* **Low Satisfaction:** Schedule an immediate customer service call.
  4. *(High)* **Frequent Support Calls:** Investigate and resolve recurring issues.
  5. *(Medium)* **High Monthly Charges:** Offer a suitable loyalty discount or alternative plan.
  6. *(Medium)* **Late Payments:** Provide flexible payment options.
  7. *(Medium)* **Limited Services:** Recommend relevant additional services.

---

## 11. Visualizations & Screenshots

Generated evaluation charts are saved automatically in `outputs/charts/`:
- `outputs/charts/model_comparison.png`
- `outputs/charts/precision_recall_comparison.png`
- `outputs/charts/roc_curves.png`
- `outputs/charts/confusion_matrix_best.png`
- `outputs/charts/feature_importance_best.png`

When preparing your internship submission, capture at least 5 screenshots of the running Streamlit dashboard pages (Home, Dataset Analysis, Model Training, Churn Prediction, At-Risk Customers, Reports) and place them inside the `screenshots/` directory.

---

## 12. Future Enhancements

- Hyperparameter tuning via `GridSearchCV` / `RandomizedSearchCV` with cross-validation
- Individual waterfall SHAP force plots for per-customer prediction explanations
- Automated scheduled batch scoring & CRM webhook integration for retention alerts
- Uplift modeling and A/B test tracking to measure true causal retention impact
