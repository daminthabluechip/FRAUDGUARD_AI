"""Tests for risk summary, accuracy metric, transaction explanation, combined score and platform status."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import DATA_SAMPLE, FEATURE_COLUMNS, REPORTS_DIR
from src.detector import add_rule_layer, explain, load_model, predict, summarize
from src.risk import combine_scores

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module")
def results():
    return predict(pd.read_csv(DATA_SAMPLE / "creditcard_sample.csv"))


# ---- accuracy metric ---------------------------------------------------------
def test_metrics_include_accuracy():
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text())
    assert all("accuracy" in m and 0 < m["accuracy"] <= 1 for m in metrics)


# ---- explanation -------------------------------------------------------------
@pytest.mark.parametrize("pick", ["max", "min", "mid"])
def test_explanation_adds_up_to_model_probability(results, pick):
    prob = results["Fraud_Probability"]
    i = {"max": prob.idxmax(), "min": prob.idxmin(), "mid": prob.sub(prob.median()).abs().idxmin()}[pick]
    table, base = explain(results.loc[[i]], top_n=len(FEATURE_COLUMNS))
    assert base + table["Contribution"].sum() == pytest.approx(prob[i], abs=0.01)


def test_explanation_top_features_and_direction(results):
    i = results["Fraud_Probability"].idxmax()
    table, _ = explain(results.loc[[i]], top_n=5)
    assert len(table) == 5
    assert table["Contribution"].abs().is_monotonic_decreasing
    assert table.iloc[0]["Direction"] == "Raises fraud risk"


def test_explain_matches_model_prediction_on_raw_probability(results):
    model, features = load_model()
    row = results.loc[[results["Fraud_Probability"].idxmax()]]
    table, base = explain(row, top_n=len(features))
    expected = model.predict_proba(row[features])[0, 1] * 100
    assert base + table["Contribution"].sum() == pytest.approx(expected, abs=1e-6)


# ---- combined score ----------------------------------------------------------
def test_combine_scores():
    ml = [10, 10, 50, 50, 95, 80]
    rule = [0, 50, 0, 50, 90, 0]
    assert list(combine_scores(ml, rule)) == [10, 50, 50, 60, 100, 80]


def test_rule_layer_keeps_ml_columns_and_flags_large_amounts(results):
    out = add_rule_layer(results, amount_threshold=2000)
    pd.testing.assert_series_equal(out["Risk_Score"], results["Risk_Score"])
    big = out["Amount"] >= 2000
    assert big.any()
    assert (out.loc[big, "Rule_Flags"] == "high_amount").all() and (out.loc[~big, "Rule_Score"] == 0).all()
    assert (out["Combined_Score"] >= out["Risk_Score"]).all()
    assert summarize(out, "Combined_Level")["total"] == len(out)


def test_rule_layer_uses_rapid_rule_when_user_columns_exist(results):
    df = results.head(8).copy()
    df["user_id"] = 1
    df["timestamp"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(8) * 5, unit="s")
    out = add_rule_layer(df)
    assert out["Rule_Flags"].str.contains("rapid_transactions").any()


# ---- app ---------------------------------------------------------------------
def open_analysis() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.sidebar.radio[0].set_value("Transaction analysis").run()
    return at


def test_platform_status_in_sidebar():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert any("Model loaded" in s.value for s in at.sidebar.success)


def test_risk_cards_and_investigation_ml_only():
    at = open_analysis()
    next(b for b in at.button if "sample dataset" in b.label).click().run()
    next(b for b in at.button if b.label == "Run fraud detection").click().run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert all(f"{lvl} RISK" in text for lvl in ("LOW", "MEDIUM", "HIGH"))
    assert any(sb.label.startswith("Select a transaction") for sb in at.selectbox)
    assert not [r for r in at.radio if r.label == "Risk basis"]  # no rules, no basis switch


def test_combined_basis_flow():
    at = open_analysis()
    next(b for b in at.button if "sample dataset" in b.label).click().run()
    next(c for c in at.checkbox if "rule-based checks" in c.label).check().run()
    next(b for b in at.button if b.label == "Run fraud detection").click().run()
    basis = next(r for r in at.radio if r.label == "Risk basis")
    basis.set_value("ML + rules").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(sb.label.startswith("Select a transaction") for sb in at.selectbox)


# ---- model loading -----------------------------------------------------------
def test_load_model_gives_clear_error_on_incompatible_pickle(monkeypatch):
    import joblib

    load_model.cache_clear()
    monkeypatch.setattr(joblib, "load", lambda *a, **k: (_ for _ in ()).throw(TypeError("__cinit__() takes exactly 3 positional arguments")))
    with pytest.raises(RuntimeError, match="scikit-learn"):
        load_model()
    monkeypatch.undo()
    load_model.cache_clear()
    assert load_model()[0] is not None
