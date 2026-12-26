"""Train the three notebook models from the command line and print their scores.

Usage:
    python train.py WA_Fn-UseC_-Telco-Customer-Churn.csv

Uses the same split and settings as customer_churn_prediction.ipynb, so the
numbers should match the README table.
"""
import argparse

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from churn_data import load

SEED = 42


def make_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, solver="liblinear"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, random_state=SEED
        ),
        "Random Forest, class-weighted": RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced", random_state=SEED
        ),
    }


def evaluate(X, y, test_size=0.2):
    """Fit every model on one split and return a list of score dicts."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED
    )
    rows = []
    for name, model in make_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "recall": recall_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
                "roc_auc": roc_auc_score(y_test, proba),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", help="path to the Kaggle Telco churn CSV")
    args = parser.parse_args()

    X, y = load(args.csv)
    print(f"{len(y)} customers, churn rate {y.mean():.3f}")
    print(f"{'model':32} {'acc':>6} {'recall':>7} {'prec':>6} {'auc':>6}")
    for r in evaluate(X, y):
        print(
            f"{r['model']:32} {r['accuracy']:6.3f} {r['recall']:7.3f} "
            f"{r['precision']:6.3f} {r['roc_auc']:6.3f}"
        )


if __name__ == "__main__":
    main()
