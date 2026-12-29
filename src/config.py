"""Shared paths and constants for FraudGuard AI."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_SAMPLE = ROOT / "data" / "sample"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RAW_CSV = DATA_RAW / "creditcard.csv"
MODEL_PATH = MODELS_DIR / "rf_model.joblib"
FEATURES_PATH = MODELS_DIR / "feature_columns.json"

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COLUMN = "Class"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Risk levels (score = fraud probability x 100)
RISK_MEDIUM_MIN = 40
RISK_HIGH_MIN = 70
