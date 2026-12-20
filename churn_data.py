"""Data cleaning and feature building for the Telco churn notebook.

These functions repeat the steps in customer_churn_prediction.ipynb so they
can be tested without the Kaggle CSV.
"""
import pandas as pd

ID_COLUMN = "customerID"
TARGET = "Churn"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Make TotalCharges numeric, drop rows with missing values, map Churn to 0/1."""
    out = df.copy()
    # TotalCharges is stored as text and is a blank string for new customers.
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out = out.dropna()
    out[TARGET] = out[TARGET].map({"Yes": 1, "No": 0})
    if out[TARGET].isna().any():
        raise ValueError("Churn column must only contain 'Yes' or 'No'")
    out[TARGET] = out[TARGET].astype(int)
    return out


def build_features(df: pd.DataFrame):
    """Drop the ID, one-hot encode the text columns, and split into X and y."""
    data = df.drop(columns=[ID_COLUMN], errors="ignore")
    encoded = pd.get_dummies(data, drop_first=True)
    X = encoded.drop(columns=[TARGET])
    y = encoded[TARGET]
    return X, y


def load(path: str):
    """Read the Kaggle CSV and return X, y ready for train_test_split."""
    return build_features(clean(pd.read_csv(path)))
