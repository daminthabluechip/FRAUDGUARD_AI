# FraudGuard AI

An intelligent multi-type fraud detection and risk monitoring platform. The MVP detects credit card transaction fraud with a Random Forest model and shows results in a Streamlit dashboard.

## Features (MVP)

- CSV upload and validation of the 30 model features (`Time`, `V1`–`V28`, `Amount`)
- Fraud probability and Fraud / Legitimate prediction for each transaction
- Risk score from 0 to 100: Low (0–39), Medium (40–69), High (70–100)
- Interactive charts and downloadable results
- Risk level summary cards and a per-transaction investigation view that explains which features raised or lowered the fraud probability
- Optional rule-based checks (extension) with a combined ML + rules score

## Project structure

```
data/raw/        Kaggle dataset (not committed)
data/sample/     Small sample CSV for testing the app
notebooks/       EDA and model development
src/             Training, detection, risk scoring and rules
models/          Saved model and feature list
reports/         Evaluation metrics and figures
tests/           Unit tests
app.py           Streamlit application
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements-dev.txt
```

## Dataset

Download the [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset from Kaggle and place `creditcard.csv` in `data/raw/`.

The file is about 144 MB, so it is excluded from git.

## Run

```bash
streamlit run app.py
```

## Disclaimer

FraudGuard AI is a decision-support prototype. It does not block transactions or replace professional fraud investigation.
