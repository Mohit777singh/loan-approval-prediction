# FinVerse — Loan Approval Prediction & Intelligence Platform

An end-to-end machine learning project that predicts loan approval outcomes from applicant
data, and ships that model inside an interactive Streamlit dashboard for exploring the data,
auditing the cleaning process, and generating live approval recommendations.

> ⚠️ **Disclaimer:** This project uses a demonstration dataset and a simple Logistic Regression
> model. It is built for learning/portfolio purposes and is **not** a real credit-decisioning
> system.

## What it does

- **Data cleaning pipeline** (`clean_data.py`) — validates and cleans a raw, messy loan
  application dataset: type coercion, range checks, standardizing inconsistent labels,
  median imputation, and IQR-based outlier removal.
- **Model training** (`train_model.py`) — trains a `StandardScaler + LogisticRegression`
  scikit-learn pipeline on the cleaned data, evaluates it (accuracy, precision, recall, F1,
  ROC-AUC, confusion matrix), and saves the model + metrics to disk.
- **Interactive dashboard** (`app.py`) — a multi-page Streamlit app:
  - **Overview** — key portfolio metrics at a glance
  - **Data Quality** — a transparent audit trail of every cleaning rule applied to the raw data
  - **Portfolio Insights** — charts on approval trends, income/credit profiles, and feature correlations
  - **Loan Decision Tool** — enter applicant details and get a real-time approval
    recommendation with a confidence gauge
  - **Model Performance** — confusion matrix, ROC curve, and feature importance

## Results

| Metric | Score |
|---|---|
| Accuracy | 86.4% |
| Precision | 87.3% |
| Recall | 85.8% |
| F1 Score | 86.5% |
| ROC-AUC | 0.942 |

## Tech stack

Python · pandas · NumPy · scikit-learn · Streamlit · Plotly · joblib

## Project structure

```
.
├── app.py                       # Streamlit dashboard
├── clean_data.py                 # Data cleaning pipeline
├── train_model.py                # Model training script
├── model.pkl                     # Trained sklearn pipeline (scaler + logistic regression)
├── metrics.json                  # Saved evaluation metrics + ROC curve data
├── feature_importance.csv        # Feature importance (|coefficient|)
├── LoanUncleanedDataset.csv      # Raw input data
├── LoanCleanedDataset.csv        # Cleaned output data
├── notebook/
│   └── LoanApplicationSystem.ipynb   # Original exploratory notebook
├── requirements.txt
└── README.md
```

## Running it locally

```bash
# 1. Clone the repo and move into it
git clone <your-repo-url>
cd LoanApprovalPrediction

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Re)train the model — regenerates model.pkl, metrics.json, feature_importance.csv
python train_model.py

# 5. Launch the dashboard
streamlit run app.py
```

## Data source

The dataset used here (`LoanUncleanedDataset.csv`) is a synthetic/practice loan-application
dataset used for learning purposes. *(If yours comes from a specific source such as Kaggle,
add a link here — this matters for credibility on a resume project.)*

## Possible next steps

- Try additional models (Random Forest, XGBoost) and compare against the Logistic Regression baseline
- Add k-fold cross-validation and hyperparameter tuning
- Add SHAP-based explainability for individual predictions
- Deploy the Streamlit app (e.g. Streamlit Community Cloud) and link the live demo here
