"""Headless UI tests with Streamlit's AppTest (file upload itself is not simulated)."""
import pytest
from streamlit.testing.v1 import AppTest

from pathlib import Path

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def open_page(name: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value(name).run()
    return at


@pytest.mark.parametrize("page", ["Dashboard", "Transaction analysis", "Rule-based monitoring", "About"])
def test_pages_render_without_errors(page):
    at = open_page(page)
    assert not at.exception, [e.value for e in at.exception]


def test_sample_analysis_flow():
    at = open_page("Transaction analysis")
    next(b for b in at.button if "sample dataset" in b.label).click().run()
    assert any("Dataset loaded" in s.value for s in at.success)
    next(b for b in at.button if b.label == "Run fraud detection").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("completed successfully" in s.value for s in at.success)
    labels = [m.label for m in at.multiselect]
    assert "Risk level" in labels and "Prediction" in labels


def test_rules_page_with_synthetic_sample():
    at = open_page("Rule-based monitoring")
    assert not at.exception
    assert any("Records flagged" in c.value for c in at.caption)
