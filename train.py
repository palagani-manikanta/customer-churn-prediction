"""Train the three notebook models from the command line and print their scores.

Usage:
    python train.py WA_Fn-UseC_-Telco-Customer-Churn.csv
    python train.py WA_Fn-UseC_-Telco-Customer-Churn.csv --cv 5

Uses the same split and settings as customer_churn_prediction.ipynb, so the
numbers should match the README table.
"""
import argparse

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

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


def cross_validate_models(X, y, folds=5):
    """Stratified k-fold CV for every model. Returns mean and std per metric.

    One 80/20 split can be lucky or unlucky. The spread across folds shows
    how much the scores move when the test customers change.
    """
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    metrics = ("accuracy", "recall", "precision", "roc_auc")
    rows = []
    for name, model in make_models().items():
        scores = cross_validate(model, X, y, cv=cv, scoring=metrics)
        row = {"model": name}
        for m in metrics:
            vals = scores[f"test_{m}"]
            row[m] = vals.mean()
            row[f"{m}_std"] = vals.std()
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", help="path to the Kaggle Telco churn CSV")
    parser.add_argument(
        "--cv", type=int, metavar="K", help="also run stratified K-fold cross-validation"
    )
    args = parser.parse_args()

    X, y = load(args.csv)
    print(f"{len(y)} customers, churn rate {y.mean():.3f}")
    print(f"{'model':32} {'acc':>6} {'recall':>7} {'prec':>6} {'auc':>6}")
    for r in evaluate(X, y):
        print(
            f"{r['model']:32} {r['accuracy']:6.3f} {r['recall']:7.3f} "
            f"{r['precision']:6.3f} {r['roc_auc']:6.3f}"
        )

    if args.cv:
        print(f"\n{args.cv}-fold stratified CV, mean +/- std across folds")
        for r in cross_validate_models(X, y, folds=args.cv):
            cells = " ".join(
                f"{m}={r[m]:.3f}+/-{r[m + '_std']:.3f}"
                for m in ("accuracy", "recall", "precision", "roc_auc")
            )
            print(f"{r['model']:32} {cells}")


if __name__ == "__main__":
    main()
