import numpy as np
import pandas as pd
import pytest

from src.config import DATA_SAMPLE, FEATURE_COLUMNS
from src.detector import DataValidationError, predict, summarize, validate
from src.risk import risk_level, risk_score
from src.rules import detect_account_takeover, detect_payment_fraud, rapid_transactions
from src.synthetic import make_logins, make_payments


def sample_df(n=50):
    return pd.read_csv(DATA_SAMPLE / "creditcard_sample.csv").head(n)


# ---- risk --------------------------------------------------------------------
@pytest.mark.parametrize(
    "prob,score,level",
    [(0.0, 0, "Low"), (0.39, 39, "Low"), (0.40, 40, "Medium"), (0.69, 69, "Medium"), (0.70, 70, "High"), (1.0, 100, "High")],
)
def test_risk_levels(prob, score, level):
    s = risk_score([prob])
    assert s[0] == score
    assert risk_level(s).iloc[0] == level


def test_risk_score_is_clipped():
    assert list(risk_score([-0.5, 1.5])) == [0, 100]


# ---- validation --------------------------------------------------------------
def test_validate_accepts_valid_data_and_ignores_class():
    X = validate(sample_df())
    assert list(X.columns) == FEATURE_COLUMNS


def test_validate_rejects_empty():
    with pytest.raises(DataValidationError):
        validate(pd.DataFrame())


def test_validate_rejects_missing_column():
    with pytest.raises(DataValidationError, match="V5"):
        validate(sample_df().drop(columns=["V5"]))


def test_validate_rejects_text_missing_and_inf():
    df = sample_df().astype({"Amount": object})
    df.loc[df.index[0], "Amount"] = "abc"
    df.loc[df.index[1], "V1"] = np.nan
    df.loc[df.index[2], "V2"] = np.inf
    with pytest.raises(DataValidationError) as e:
        validate(df)
    text = " ".join(e.value.errors)
    assert "non-numeric" in text and "missing value" in text and "infinite" in text


def test_validate_strips_column_whitespace():
    df = sample_df().rename(columns={"V1": " V1 "})
    assert "V1" in validate(df).columns


# ---- prediction --------------------------------------------------------------
def test_predict_adds_columns_and_is_consistent():
    out = predict(pd.read_csv(DATA_SAMPLE / "creditcard_sample.csv"))
    assert {"Fraud_Probability", "Prediction", "Risk_Score", "Risk_Level"} <= set(out.columns)
    assert out["Risk_Score"].between(0, 100).all()
    assert (out.loc[out.Prediction == "Fraud", "Risk_Score"] >= 50).all()
    s = summarize(out)
    assert s["total"] == len(out) and sum(s["risk_counts"].values()) == len(out)


def test_predict_does_not_modify_input():
    df = sample_df()
    before = df.copy()
    predict(df)
    pd.testing.assert_frame_equal(df, before)


# ---- rules -------------------------------------------------------------------
def _recall_precision(result, flagged_col):
    """Attack-level recall (an attack is caught if any of its rows is flagged) and row-level precision.

    Rules only fire once a threshold is crossed (e.g. the 5th failed login), so the
    first rows of an attack are not flagged by design; row-level recall would be misleading.
    """
    flagged = result[flagged_col]
    attack = result["is_attack"] == 1
    caught = (flagged & attack).groupby(result["user_id"]).any()[result[attack]["user_id"].unique()]
    return caught.mean(), (flagged & attack).sum() / max(flagged.sum(), 1)


def test_ato_rules_catch_attacks():
    res = detect_account_takeover(make_logins())
    res["flagged"] = res["Rule_Score"] >= 70
    recall, precision = _recall_precision(res, "flagged")
    assert recall > 0.5 and precision > 0.8


def test_payment_rules_catch_attacks():
    res = detect_payment_fraud(make_payments(), amount_threshold=25000)
    res["flagged"] = res["Rule_Score"] > 0
    recall, precision = _recall_precision(res, "flagged")
    assert recall > 0.5 and precision > 0.8


def test_rapid_transactions_threshold():
    t0 = pd.Timestamp("2026-01-01")
    df = pd.DataFrame({"user_id": 1, "timestamp": [t0 + pd.Timedelta(seconds=5 * i) for i in range(6)], "amount": 10})
    assert list(rapid_transactions(df, max_tx=5)) == [False] * 4 + [True] * 2


def test_rules_preserve_index_order():
    logins = make_logins().sample(frac=1, random_state=1)  # shuffled index
    res = detect_account_takeover(logins)
    assert (res.index == logins.index).all()
