"""Check the Kaggle dataset and create a small sample CSV for the app.

Usage:
    python -m src.check_data
"""
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_SAMPLE, FEATURE_COLUMNS, RANDOM_STATE, RAW_CSV, TARGET_COLUMN

SAMPLE_ROWS = 10_000


def main() -> None:
    if not RAW_CSV.exists():
        sys.exit(f"Dataset not found: {RAW_CSV}\nDownload creditcard.csv from Kaggle and place it there.")

    df = pd.read_csv(RAW_CSV)
    print(f"Rows: {len(df):,}  Columns: {df.shape[1]}")

    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns: {missing}")

    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Duplicate rows: {int(df.duplicated().sum()):,}")

    counts = df[TARGET_COLUMN].value_counts()
    fraud = int(counts.get(1, 0))
    print(f"Legitimate: {int(counts.get(0, 0)):,}  Fraud: {fraud:,}  ({fraud / len(df):.3%})")

    # Stratified sample so the sample keeps some fraud cases
    sample, _ = train_test_split(
        df, train_size=SAMPLE_ROWS, stratify=df[TARGET_COLUMN], random_state=RANDOM_STATE
    )
    DATA_SAMPLE.mkdir(parents=True, exist_ok=True)
    out = DATA_SAMPLE / "creditcard_sample.csv"
    sample.to_csv(out, index=False)
    print(f"Sample saved: {out} ({len(sample):,} rows, {int(sample[TARGET_COLUMN].sum())} fraud)")


if __name__ == "__main__":
    main()
