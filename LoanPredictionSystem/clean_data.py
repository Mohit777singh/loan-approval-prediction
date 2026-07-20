"""
clean_data.py
--------------
Mirrors the exact cleaning steps from LoanApplicationSystem.ipynb:
  1. Convert each numeric column to numeric (invalid text -> NaN)
  2. Drop rows outside the valid range for each column (this also drops NaNs,
     since NaN comparisons are always False)
  3. Standardize 'Loan Status' text variants into clean 0/1
  4. Median-impute any leftover missing values
  5. Remove outliers using the IQR method
  6. Drop the 'Rural' column (dummy variable trap - Semi-Urban=0 & Urban=0 already implies Rural)
"""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

NUM_COLS = [
    "Age", "Monthly Income (Rupees)", "Guarantor Income (Rupees)",
    "Loan Amount (Rupees)", "Loan Duration (Month)", "CIBIL Score",
    "Employment Years", "Existing Loans"
]

LOAN_STATUS_MAP = {
    "1": 1, "0": 0, 1: 1, 0: 0,
    "YES": 1, "NO": 0, "Yes": 1, "No": 0,
    "approve": 1, "reject": 0, "one": 1, "zero": 0,
}

# Final feature columns used to train / predict (matches X = df.drop('Loan Status', axis=1)
# after 'Rural' has been dropped)
FEATURE_COLUMNS = [
    "Age", "Monthly Income (Rupees)", "Guarantor Income (Rupees)",
    "Loan Amount (Rupees)", "Loan Duration (Month)", "CIBIL Score",
    "Employment Years", "Existing Loans", "Semi-Urban", "Urban",
]


def load_and_clean(path_or_buffer):
    df = pd.read_csv(path_or_buffer)

    # --- Age ---
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df = df[(df["Age"] >= 18) & (df["Age"] <= 80)]

    # --- Monthly Income ---
    df["Monthly Income (Rupees)"] = pd.to_numeric(df["Monthly Income (Rupees)"], errors="coerce")
    df = df[df["Monthly Income (Rupees)"] > 0]
    df = df.dropna(subset=["Monthly Income (Rupees)"])

    # --- Guarantor Income ---
    df["Guarantor Income (Rupees)"] = pd.to_numeric(df["Guarantor Income (Rupees)"], errors="coerce")
    df = df[df["Guarantor Income (Rupees)"] >= 0]
    df = df.dropna(subset=["Guarantor Income (Rupees)"])

    # --- Loan Amount ---
    df["Loan Amount (Rupees)"] = pd.to_numeric(df["Loan Amount (Rupees)"], errors="coerce")
    df = df[df["Loan Amount (Rupees)"] > 0]
    df = df.dropna(subset=["Loan Amount (Rupees)"])

    # --- Loan Duration ---
    df["Loan Duration (Month)"] = pd.to_numeric(df["Loan Duration (Month)"], errors="coerce")
    df = df[df["Loan Duration (Month)"] > 0]
    df = df.dropna(subset=["Loan Duration (Month)"])

    # --- CIBIL Score ---
    df["CIBIL Score"] = pd.to_numeric(df["CIBIL Score"], errors="coerce")
    df = df[(df["CIBIL Score"] >= 300) & (df["CIBIL Score"] <= 900)]
    df = df.dropna(subset=["CIBIL Score"])

    # --- Employment Years ---
    df["Employment Years"] = pd.to_numeric(df["Employment Years"], errors="coerce")
    df = df[df["Employment Years"] >= 0]
    df = df.dropna(subset=["Employment Years"])

    # --- Existing Loans ---
    df["Existing Loans"] = pd.to_numeric(df["Existing Loans"], errors="coerce")
    df = df[df["Existing Loans"] >= 0]
    df = df.dropna(subset=["Existing Loans"])

    # --- Loan Status ---
    df["Loan Status"] = df["Loan Status"].map(LOAN_STATUS_MAP)
    df = df.dropna(subset=["Loan Status"])
    df["Loan Status"] = df["Loan Status"].astype(int)

    # --- Median-impute any leftover missing values ---
    imputer = SimpleImputer(strategy="median")
    df[NUM_COLS] = imputer.fit_transform(df[NUM_COLS])

    # --- Remove outliers (IQR method) ---
    for col in NUM_COLS:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower) & (df[col] <= upper)]

    # --- Drop Rural (dummy variable trap) ---
    df = df.drop(columns=["Rural"])

    df = df.reset_index(drop=True)
    return df


if __name__ == "__main__":
    cleaned = load_and_clean("LoanUncleanedDataset.csv")
    print("Cleaned shape:", cleaned.shape)
    print(cleaned.isnull().sum())
    cleaned.to_csv("LoanCleanedDataset.csv", index=False)
    print("Saved LoanCleanedDataset.csv")