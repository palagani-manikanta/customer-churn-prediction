import numpy as np
import pandas as pd

from train import cross_validate_models, evaluate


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
