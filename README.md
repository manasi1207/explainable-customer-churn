# Retain — Explainable Customer Churn Prediction

An end-to-end ML portfolio project: SQL joins, cleaning, supervised learning, imbalance weighting, validation-only threshold tuning, held-out evaluation, SHAP explanations and an interactive Streamlit dashboard.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
python -m pytest -q
```

## Data and methodology
The training script downloads the public [IBM Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d) CSV from its source, or accepts `--data path.csv`. The third-party dataset and trained binary are not bundled. Data is staged in two SQLite tables, joined on a unique customer ID and converted to model features. Gender and age-related SeniorCitizen fields are deliberately excluded. Missing numeric values are imputed inside the pipeline, and unseen categories are handled.

A stratified 20% holdout is separated before model selection. The remaining observations are split into training and validation folds. Logistic regression and XGBoost receive class balancing, preprocessing fit on training only, 3-fold cross-validation, and thresholds selected on validation F1. Results on the holdout are stored in `artifacts/metrics.json`. XGBoost is retained in the demo specifically for TreeSHAP explanation even if logistic regression has a better evaluation metric. SHAP shows per-prediction log-odds contributions and mean absolute influence on a holdout subset, not causation. The scores are uncalibrated model estimates, not guaranteed probabilities.

## Portfolio defense
Discuss leakage prevention, target imbalance, precision-recall versus ROC-AUC, decision thresholds, one-hot encoding and SHAP. This is an educational prototype, not an automated business decision system; production use requires calibration, drift monitoring, representative data and review.

### Recorded experiment
Using 7,043 sample records (4,507 training, 1,127 validation, 1,409 test), XGBoost obtained ROC-AUC **0.8423**, F1 **0.6176**, precision **0.5626**, and recall **0.6845** at the validation-selected threshold of 0.62. The logistic-regression baseline obtained ROC-AUC 0.8408 and F1 0.6150. These figures describe this dataset and split only. See `artifacts/metrics.json` for model comparison, confusion matrices and top SHAP features.
