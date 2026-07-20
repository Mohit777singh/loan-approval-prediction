"""
train_model.py
---------------
Reproduces the Logistic Regression model from LoanApplicationSystem.ipynb
(StandardScaler + LogisticRegression, same train/test split, same random_state)
and — unlike the notebook — actually SAVES it to disk so app.py can load it.

Run this once:
    python train_model.py

Produces:
    model.pkl              (sklearn Pipeline: scaler + logistic regression)
    metrics.json
    feature_importance.csv (based on absolute coefficient magnitude)
"""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)

from clean_data import load_and_clean, FEATURE_COLUMNS

RANDOM_STATE = 42


def main():
    df = load_and_clean("LoanUncleanedDataset.csv")
    df.to_csv("LoanCleanedDataset.csv", index=False)

    X = df[FEATURE_COLUMNS]
    y = df["Loan Status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "approval_rate": round(float(y.mean()), 4),
        "training_accuracy": round(pipeline.score(X_train, y_train), 4),
    }

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

    # Logistic Regression doesn't have feature_importances_, use |coefficient|
    coefs = pipeline.named_steps["model"].coef_[0]
    fi_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": np.abs(coefs),
        "coefficient": coefs,
    }).sort_values("importance", ascending=False)

    joblib.dump(pipeline, "model.pkl")
    with open("metrics.json", "w") as f:
        json.dump({"metrics": metrics, "roc": roc_data}, f, indent=2)
    fi_df.to_csv("feature_importance.csv", index=False)

    print("Model trained and saved to model.pkl")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()