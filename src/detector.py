"""ML fraud detection: input validation, model loading and transaction prediction."""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, FEATURES_PATH, MODEL_PATH
from src.risk import risk_level, risk_score

DEFAULT_THRESHOLD = 0.5


class DataValidationError(ValueError):
    """Raised when an uploaded dataset cannot be used for prediction."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@lru_cache(maxsize=1)
def load_model():
    """Load the trained model and its feature list (cached)."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run `python -m src.train_model` first.")
    model = joblib.load(MODEL_PATH)
    features = json.loads(FEATURES_PATH.read_text()) if FEATURES_PATH.exists() else FEATURE_COLUMNS
    return model, features


def validate(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Check an uploaded dataframe and return the numeric feature matrix.

    Rejects the dataset (DataValidationError) if it is empty, has missing required
    columns, or contains missing / non-numeric / infinite values in those columns.
    The `Class` column and any other extra columns are ignored for prediction.
    """
    features = features or FEATURE_COLUMNS
    if df is None or df.empty:
        raise DataValidationError(["The uploaded file contains no rows."])

    df = df.rename(columns=lambda c: str(c).strip())
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise DataValidationError([f"Missing required columns: {', '.join(missing)}"])

    X = df[features].apply(pd.to_numeric, errors="coerce")
    errors = []
    for col in features:
        raw_missing = df[col].isna()
        bad = X[col].isna() & ~raw_missing  # present but not a number
        inf = np.isinf(X[col])
        if raw_missing.any():
            errors.append(f"'{col}': {int(raw_missing.sum())} missing value(s)")
        if bad.any():
            errors.append(f"'{col}': {int(bad.sum())} non-numeric value(s)")
        if inf.any():
            errors.append(f"'{col}': {int(inf.sum())} infinite value(s)")
    if errors:
        raise DataValidationError(errors)
    return X


def predict(df: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Validate `df`, run the model and append prediction columns.

    Added columns: Fraud_Probability (%), Prediction, Risk_Score (0-100), Risk_Level.
    """
    model, features = load_model()
    X = validate(df, features)
    proba = model.predict_proba(X)[:, 1]

    out = df.rename(columns=lambda c: str(c).strip()).copy()
    out["Fraud_Probability"] = np.round(proba * 100, 2)
    out["Prediction"] = np.where(proba >= threshold, "Fraud", "Legitimate")
    out["Risk_Score"] = risk_score(proba)
    out["Risk_Level"] = risk_level(out["Risk_Score"]).values
    return out


def summarize(results: pd.DataFrame) -> dict:
    """Headline numbers for the dashboard."""
    return {
        "total": int(len(results)),
        "fraud": int((results["Prediction"] == "Fraud").sum()),
        "high_risk": int((results["Risk_Level"] == "High").sum()),
        "risk_counts": results["Risk_Level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0).to_dict(),
    }
