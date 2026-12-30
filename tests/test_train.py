import numpy as np
import pandas as pd

from train import cross_validate_models, evaluate, pick_threshold, tune_threshold


def test_evaluate_runs_all_models_and_scores_are_valid():
    # Made-up data: 200 rows, churn depends on one feature so models can learn it.
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"tenure": rng.integers(0, 72, 200), "noise": rng.normal(size=200)})
    y = pd.Series((X["tenure"] < 20).astype(int))

    rows = evaluate(X, y)

    assert [r["model"] for r in rows] == [
        "Logistic Regression",
        "Random Forest",
        "Random Forest, class-weighted",
    ]
    for r in rows:
        for key in ("accuracy", "recall", "precision", "roc_auc"):
            assert 0.0 <= r[key] <= 1.0
        assert r["roc_auc"] > 0.9


def test_cross_validate_models_returns_mean_and_std():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"tenure": rng.integers(0, 72, 200), "noise": rng.normal(size=200)})
    y = pd.Series((X["tenure"] < 20).astype(int))

    rows = cross_validate_models(X, y, folds=3)

    assert len(rows) == 3
    for r in rows:
        for key in ("accuracy", "recall", "precision", "roc_auc"):
            assert 0.0 <= r[key] <= 1.0
            assert r[f"{key}_std"] >= 0.0
        assert r["roc_auc"] > 0.9


def test_pick_threshold_takes_highest_threshold_that_meets_recall():
    y = [1, 1, 1, 1, 0, 0]
    proba = [0.9, 0.8, 0.4, 0.2, 0.5, 0.1]
    # recall 0.5 is reached at 0.8, recall 0.75 needs going down to 0.4
    assert pick_threshold(y, proba, 0.5) == 0.8
    assert pick_threshold(y, proba, 0.75) == 0.4
    assert pick_threshold(y, proba, 1.0) == 0.2


def test_tune_threshold_reaches_target_recall_on_learnable_data():
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"tenure": rng.integers(0, 72, 300), "noise": rng.normal(size=300)})
    y = pd.Series((X["tenure"] < 20).astype(int))

    rows = tune_threshold(X, y, target_recall=0.9, folds=3)

    assert len(rows) == 3
    for r in rows:
        assert 0.0 <= r["threshold"] <= 1.0
        assert r["recall"] >= 0.8
