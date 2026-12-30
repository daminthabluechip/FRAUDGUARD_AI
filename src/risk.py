"""Risk scoring: convert fraud probability (0-1) to a 0-100 score and a risk level."""
import numpy as np
import pandas as pd

from src.config import RISK_HIGH_MIN, RISK_MEDIUM_MIN

LEVELS = ["Low", "Medium", "High"]


def risk_score(probability) -> np.ndarray:
    """Fraud probability (0-1) -> integer risk score 0-100."""
    p = np.clip(np.asarray(probability, dtype=float), 0.0, 1.0)
    return np.rint(p * 100).astype(int)


def risk_level(score) -> pd.Series:
    """Risk score -> Low (0-39), Medium (40-69), High (70-100)."""
    s = pd.Series(np.asarray(score))
    levels = np.select([s >= RISK_HIGH_MIN, s >= RISK_MEDIUM_MIN], ["High", "Medium"], default="Low")
    return pd.Series(levels, index=s.index)
