"""ML fraud detection: input validation, model loading and transaction prediction."""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, FEATURES_PATH, MODEL_PATH
from src.risk import combine_scores, risk_level, risk_score
from src.rules import detect_transaction_rules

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
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:  # usually a scikit-learn version mismatch
        import sklearn

        raise RuntimeError(
            f"The saved model could not be loaded with scikit-learn {sklearn.__version__} ({type(exc).__name__}). "
            "Install the pinned versions with `pip install -r requirements.txt`, or retrain with `python -m src.train_model`."
        ) from exc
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


def add_rule_layer(results: pd.DataFrame, amount_threshold: float = 2000.0) -> pd.DataFrame:
    """Add rule results and a combined ML + rules score to prediction results.

    Added columns: Rule_Flags, Rule_Score, Combined_Score, Combined_Level.
    The ML columns (Risk_Score, Risk_Level) are left unchanged.
    """
    rules = detect_transaction_rules(results, amount_threshold)
    out = results.copy()
    out["Rule_Flags"] = rules["Rule_Flags"].to_numpy()
    out["Rule_Score"] = rules["Rule_Score"].to_numpy()
    out["Combined_Score"] = combine_scores(out["Risk_Score"], out["Rule_Score"])
    out["Combined_Level"] = risk_level(out["Combined_Score"]).to_numpy()
    return out


def explain(row: pd.DataFrame, top_n: int = 8) -> tuple[pd.DataFrame, float]:
    """Explain one transaction's fraud probability with per-feature contributions.

    Walks the decision path of every tree and credits the change in fraud probability at
    each split to the feature used (Saabas method). For every transaction:
        base probability + sum(contributions) == model fraud probability
    Returns (table of the top_n features by absolute contribution, base probability in %).
    Contributions are in percentage points; positive values push towards fraud.
    """
    model, features = load_model()
    X = validate(row.iloc[[0]], features)
    x = X.to_numpy(dtype=np.float32)

    contrib = np.zeros(len(features))
    base = 0.0
    for tree in model.estimators_:
        values = tree.tree_.value[:, 0, :]
        p_fraud = values[:, 1] / values.sum(axis=1)
        path = np.sort(tree.decision_path(x).indices)  # node ids grow from root to leaf
        base += p_fraud[path[0]]
        for parent, child in zip(path[:-1], path[1:]):
            contrib[tree.tree_.feature[parent]] += p_fraud[child] - p_fraud[parent]
    n = len(model.estimators_)
    contrib, base = contrib / n * 100, base / n * 100

    table = pd.DataFrame({"Feature": features, "Value": X.iloc[0].to_numpy(), "Contribution": contrib})
    table["Direction"] = np.where(table["Contribution"] >= 0, "Raises fraud risk", "Lowers fraud risk")
    order = table["Contribution"].abs().sort_values(ascending=False).index[:top_n]
    return table.loc[order].reset_index(drop=True), float(base)


def summarize(results: pd.DataFrame, level_col: str = "Risk_Level") -> dict:
    """Headline numbers for the dashboard (`level_col` selects ML-only or combined levels)."""
    return {
        "total": int(len(results)),
        "fraud": int((results["Prediction"] == "Fraud").sum()),
        "high_risk": int((results[level_col] == "High").sum()),
        "risk_counts": results[level_col].value_counts().reindex(["Low", "Medium", "High"], fill_value=0).to_dict(),
    }
