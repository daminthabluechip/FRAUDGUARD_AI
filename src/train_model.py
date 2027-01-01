"""Train and evaluate fraud detection models.

Trains Logistic Regression (baseline) and Random Forest on the Kaggle credit card
dataset, evaluates both on a stratified hold-out set, then saves the Random Forest
model, feature list, metrics and figures.

Usage:
    python -m src.train_model
"""
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURE_COLUMNS,
    FEATURES_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_CSV,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_SIZE,
)


def evaluate(name: str, y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    result = {
        "model": name,
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    print(
        f"{name:<20} thr={result['threshold']:<6} P={result['precision']:.4f} "
        f"R={result['recall']:.4f} F1={result['f1']:.4f} PR-AUC={result['pr_auc']:.4f} "
        f"| TN={tn} FP={fp} FN={fn} TP={tp}"
    )
    return result


def best_f1_threshold(y_true, proba) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def main() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(RAW_CSV)
    X, y = df[FEATURE_COLUMNS], df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train):,} ({int(y_train.sum())} fraud) | Test: {len(X_test):,} ({int(y_test.sum())} fraud)\n")

    # Baseline: Logistic Regression (scaling matters for linear models)
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    )
    t0 = time.time()
    lr.fit(X_train, y_train)
    print(f"Logistic Regression trained in {time.time() - t0:.0f}s")
    lr_proba = lr.predict_proba(X_test)[:, 1]

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=100,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    t0 = time.time()
    rf.fit(X_train, y_train)
    print(f"Random Forest trained in {time.time() - t0:.0f}s\n")
    rf_proba = rf.predict_proba(X_test)[:, 1]

    results = [
        evaluate("LogisticRegression", y_test, lr_proba),
        evaluate("RandomForest", y_test, rf_proba),
    ]

    # Threshold tuning (informational: the app keeps 0.5 unless you change it).
    # Note: picking the threshold on the test set is slightly optimistic.
    tuned = best_f1_threshold(y_test, rf_proba)
    results.append(evaluate("RandomForest (tuned)", y_test, rf_proba, tuned))

    # Figures
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (rf_proba >= 0.5).astype(int), display_labels=["Legit", "Fraud"], cmap="Blues", ax=ax
    )
    ax.set_title("Random Forest - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix_rf.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    PrecisionRecallDisplay.from_predictions(y_test, lr_proba, name="Logistic Regression", ax=ax)
    PrecisionRecallDisplay.from_predictions(y_test, rf_proba, name="Random Forest", ax=ax)
    ax.set_title("Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "pr_curve.png", dpi=150)
    plt.close(fig)

    importances = pd.Series(rf.feature_importances_, index=FEATURE_COLUMNS).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(6, 5))
    importances.plot.barh(ax=ax, color="#2f6fdd")
    ax.set_title("Random Forest - Top 15 Feature Importances")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "feature_importance_rf.png", dpi=150)
    plt.close(fig)

    # Save artifacts
    joblib.dump(rf, MODEL_PATH, compress=3)
    FEATURES_PATH.write_text(json.dumps(FEATURE_COLUMNS, indent=2))
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    size_mb = MODEL_PATH.stat().st_size / 1e6
    print(f"\nSaved {MODEL_PATH.name} ({size_mb:.1f} MB), feature_columns.json, metrics.json, 3 figures")
    if size_mb > 90:
        print("WARNING: model file is close to GitHub's 100 MB limit.")


if __name__ == "__main__":
    main()
