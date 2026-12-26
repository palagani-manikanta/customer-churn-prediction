import pandas as pd
import pytest

from churn_data import build_features, clean


@pytest.fixture
def raw():
    # Small made-up sample with the same column types as the Kaggle file.
    return pd.DataFrame(
        {
            "customerID": ["0001-A", "0002-B", "0003-C", "0004-D"],
            "gender": ["Female", "Male", "Male", "Female"],
            "SeniorCitizen": [0, 1, 0, 0],
            "tenure": [1, 34, 0, 45],
            "Contract": ["Month-to-month", "One year", "Month-to-month", "Two year"],
            "MonthlyCharges": [29.85, 56.95, 20.0, 42.3],
            "TotalCharges": ["29.85", "1889.5", " ", "1840.75"],
            "Churn": ["No", "Yes", "No", "Yes"],
        }
    )


def test_clean_drops_blank_total_charges(raw):
    out = clean(raw)
    assert len(out) == 3
    assert "0003-C" not in out["customerID"].values
    assert out["TotalCharges"].dtype == float


def test_clean_maps_churn_to_int(raw):
    out = clean(raw)
    assert out["Churn"].tolist() == [0, 1, 1]


def test_clean_rejects_unknown_churn_label(raw):
    raw.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError):
        clean(raw)


def test_clean_does_not_change_input(raw):
    before = raw.copy()
    clean(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_build_features_has_no_id_columns(raw):
    X, y = build_features(clean(raw))
    assert not any(c.startswith("customerID") for c in X.columns)
    assert "Churn" not in X.columns
    assert len(X) == len(y) == 3


def test_build_features_one_hot_with_drop_first(raw):
    X, _ = build_features(clean(raw))
    # 'Female' is dropped as the base level, 'Male' stays.
    assert "gender_Male" in X.columns
    assert "gender_Female" not in X.columns
    # Month-to-month is the base level for Contract.
    assert {"Contract_One year", "Contract_Two year"} <= set(X.columns)
