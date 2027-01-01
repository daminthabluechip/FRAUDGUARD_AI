"""Risk scoring: convert fraud probability (0-1) to a 0-100 score and a risk level."""
import numpy as np
import pandas as pd

from src.config import RISK_HIGH_MIN, RISK_MEDIUM_MIN

LEVELS = ["Low", "Medium", "High"]


def risk_score(probability) -> np.ndarray:
    """Fraud probability (0-1) -> integer risk score 0-100."""
    p = np.clip(np.asarray(probability, dtype=float), 0.0, 1.0)
    return np.rint(p * 100).astype(int)


CORROBORATION_BONUS = 10


def combine_scores(ml_score, rule_score) -> np.ndarray:
    """Combine the ML risk score and the rule score (both 0-100).

    The higher of the two is used, so either source alone can raise an alert.
    When both are at least Medium they corroborate each other, so +10 is added (capped at 100).
    """
    ml = np.asarray(ml_score, dtype=int)
    rule = np.asarray(rule_score, dtype=int)
    both = (ml >= RISK_MEDIUM_MIN) & (rule >= RISK_MEDIUM_MIN)
    return np.minimum(np.maximum(ml, rule) + np.where(both, CORROBORATION_BONUS, 0), 100)


def risk_level(score) -> pd.Series:
    """Risk score -> Low (0-39), Medium (40-69), High (70-100)."""
    s = pd.Series(np.asarray(score))
    levels = np.select([s >= RISK_HIGH_MIN, s >= RISK_MEDIUM_MIN], ["High", "Medium"], default="Low")
    return pd.Series(levels, index=s.index)
