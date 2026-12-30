"""Train the three notebook models from the command line and print their scores.

Usage:
    python train.py WA_Fn-UseC_-Telco-Customer-Churn.csv
    python train.py WA_Fn-UseC_-Telco-Customer-Churn.csv --cv 5
    python train.py WA_Fn-UseC_-Telco-Customer-Churn.csv --target-recall 0.75

Uses the same split and settings as customer_churn_prediction.ipynb, so the
numbers should match the README table.
"""
import argparse

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)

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


def pick_threshold(y_true, proba, target_recall):
    """Return the highest threshold whose churn recall is still >= target_recall.

    A higher threshold means fewer false alarms, so we take the largest one
    that still catches enough churners. Falls back to 0.0 (flag everyone).
    """
    _, recall, thresholds = precision_recall_curve(y_true, proba)
    # recall[i] is the recall when flagging proba >= thresholds[i]
    ok = thresholds[recall[:-1] >= target_recall]
    return float(ok.max()) if ok.size else 0.0


def tune_threshold(X, y, target_recall, test_size=0.2, folds=5):
    """Pick a threshold per model on the training part only, then score the test split.

    The threshold comes from out-of-fold probabilities on the training
    customers (cross_val_predict), so the test customers are never used to
    choose it. Uses the same 80/20 split as evaluate().
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    rows = []
    for name, model in make_models().items():
        oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        t = pick_threshold(y_train, oof, target_recall)
        model.fit(X_train, y_train)
        pred = (model.predict_proba(X_test)[:, 1] >= t).astype(int)
        rows.append(
            {
                "model": name,
                "threshold": t,
                "accuracy": accuracy_score(y_test, pred),
                "recall": recall_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", help="path to the Kaggle Telco churn CSV")
    parser.add_argument(
        "--cv", type=int, metavar="K", help="also run stratified K-fold cross-validation"
    )
    parser.add_argument(
        "--target-recall",
        type=float,
        metavar="R",
        help="also pick a decision threshold per model that reaches churn recall R",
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

    if args.target_recall is not None:
        print(f"\nThreshold for churn recall >= {args.target_recall} (chosen on train folds)")
        print(f"{'model':32} {'thresh':>6} {'acc':>6} {'recall':>7} {'prec':>6}")
        for r in tune_threshold(X, y, args.target_recall):
            print(
                f"{r['model']:32} {r['threshold']:6.3f} {r['accuracy']:6.3f} "
                f"{r['recall']:7.3f} {r['precision']:6.3f}"
            )


if __name__ == "__main__":
    main()
