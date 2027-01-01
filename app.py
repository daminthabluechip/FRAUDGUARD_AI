"""FraudGuard AI - Streamlit dashboard."""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import DATA_SAMPLE, REPORTS_DIR
from src.detector import DEFAULT_THRESHOLD, DataValidationError, add_rule_layer, explain, load_model, predict, summarize
from src.rules import detect_account_takeover, detect_payment_fraud

st.set_page_config(page_title="FraudGuard AI", page_icon="🛡️", layout="wide")

RISK_COLORS = {"Low": "#2e9e6b", "Medium": "#e0a030", "High": "#d64545"}
CLASS_COLORS = {"Legitimate": "#2f6fdd", "Potential Fraud": "#d64545"}
MAX_TABLE_ROWS = 1000
SAMPLE_CSV = DATA_SAMPLE / "creditcard_sample.csv"

RULE_SETS = {
    "Account takeover (login logs)": {
        "detect": detect_account_takeover,
        "columns": ["user_id", "timestamp", "success", "device_id"],
        "sample": DATA_SAMPLE / "login_logs_synthetic.csv",
    },
    "Payment fraud (payments)": {
        "detect": detect_payment_fraud,
        "columns": ["user_id", "timestamp", "amount"],
        "sample": DATA_SAMPLE / "payments_synthetic.csv",
    },
}


# ---------------------------------------------------------------- helpers
def metric_cards(items: list[tuple[str, object]]) -> None:
    for col, (label, value) in zip(st.columns(len(items)), items):
        with col.container(border=True):
            st.caption(label)
            st.subheader(f"{value:,}" if isinstance(value, int) else value)


def read_csv(source) -> pd.DataFrame | None:
    try:
        return pd.read_csv(source)
    except Exception as exc:  # unreadable / not a CSV
        st.error(f"Could not read the file as CSV: {exc}")
        return None


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# ------------------------------------------------------------------ pages
def page_dashboard() -> None:
    st.title("Welcome to FraudGuard AI")
    st.write("Intelligent transaction monitoring and fraud risk assessment.")

    st.subheader("Platform overview")
    metric_cards([("Detection engine", "Random Forest"), ("Processing mode", "Batch analysis"), ("Risk assessment", "0-100 score")])

    st.subheader("What FraudGuard AI provides")
    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        st.markdown("**Intelligent detection**")
        st.write("Analyses credit card transactions with a trained Random Forest model.")
    with c2.container(border=True):
        st.markdown("**Risk scoring**")
        st.write("Every transaction gets a 0-100 score: Low (0-39), Medium (40-69), High (70-100).")
    with c3.container(border=True):
        st.markdown("**Visual analytics**")
        st.write("Classification and risk distribution charts, filters and CSV export.")

    metrics_file = REPORTS_DIR / "metrics.json"
    if metrics_file.exists():
        st.subheader("Model performance")
        st.caption("Stratified hold-out test set (56,962 transactions, 98 fraud).")
        table = pd.DataFrame(json.loads(metrics_file.read_text()))
        shown = table.rename(
            columns={"model": "Model", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "pr_auc": "PR-AUC",
                     "tn": "TN", "fp": "FP", "fn": "FN", "tp": "TP", "threshold": "Threshold"}
        )
        st.dataframe(shown, hide_index=True, width="stretch")
        with st.expander("Evaluation figures"):
            figs = [REPORTS_DIR / f for f in ("confusion_matrix_rf.png", "pr_curve.png", "feature_importance_rf.png")]
            for col, fig in zip(st.columns(3), figs):
                if fig.exists():
                    col.image(str(fig))


def risk_summary_cards(counts: dict, total: int) -> None:
    st.subheader("Risk level summary")
    for col, level in zip(st.columns(3), ["Low", "Medium", "High"]):
        n = counts[level]
        share = f"{n / total * 100:.2f}%" if total else "0%"
        col.markdown(
            f"<div style='border-left:6px solid {RISK_COLORS[level]};background:#f2f5fb;padding:12px 16px;border-radius:6px'>"
            f"<div style='font-size:0.8rem;color:#5b6477;letter-spacing:0.05em'>{level.upper()} RISK</div>"
            f"<div style='font-size:1.7rem;font-weight:700;color:#1c2333'>{n:,}</div>"
            f"<div style='font-size:0.85rem;color:#5b6477'>{share} of transactions</div></div>",
            unsafe_allow_html=True,
        )


def show_transaction(row: pd.DataFrame, score_col: str, level_col: str) -> None:
    r = row.iloc[0]
    metric_cards([("Fraud probability", f"{r['Fraud_Probability']:.2f}%"), ("Prediction", r["Prediction"]),
                  ("Risk score", f"{int(r[score_col])} / 100"), ("Risk level", r[level_col])])
    if r.get("Rule_Flags"):
        st.info("Rules fired: " + r["Rule_Flags"].replace(";", ", "))

    table, base = explain(row, top_n=8)
    st.markdown("**Why was this transaction scored this way?**")
    st.caption(
        f"Each bar shows how much a feature moved the model's fraud probability, in percentage points "
        f"(red = towards fraud, blue = towards legitimate). The model starts from an average of {base:.2f}% "
        f"and ends at {r['Fraud_Probability']:.2f}%. V1-V28 are anonymised features in this dataset."
    )
    fig = px.bar(table.sort_values("Contribution"), x="Contribution", y="Feature", orientation="h", color="Direction",
                 color_discrete_map={"Raises fraud risk": "#d64545", "Lowers fraud risk": "#2f6fdd"})
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320, legend_title_text="", xaxis_title="Contribution (percentage points)")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(table.assign(Value=table["Value"].round(4), Contribution=table["Contribution"].round(2)),
                 hide_index=True, width="stretch")


def show_results(results: pd.DataFrame) -> None:
    basis = "ML only"
    if "Combined_Score" in results:
        basis = st.radio("Risk basis", ["ML only", "ML + rules"], horizontal=True,
                         help="ML only is the model's probability. ML + rules also uses the rule-based checks.")
    score_col, level_col = ("Combined_Score", "Combined_Level") if basis == "ML + rules" else ("Risk_Score", "Risk_Level")

    s = summarize(results, level_col)
    st.subheader("Detection summary")
    metric_cards([("Total transactions", s["total"]), ("Potential fraud", s["fraud"]), ("High risk", s["high_risk"])])

    st.subheader("Transaction analytics")
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Transaction classification**")
        counts = results["Prediction"].map({"Fraud": "Potential Fraud", "Legitimate": "Legitimate"}).value_counts().reset_index()
        counts.columns = ["Class", "Transactions"]
        fig = px.pie(counts, names="Class", values="Transactions", hole=0.55, color="Class", color_discrete_map=CLASS_COLORS)
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320)
        st.plotly_chart(fig, width="stretch")
    with right.container(border=True):
        st.markdown("**Transaction risk distribution**")
        risk = pd.DataFrame({"Risk level": list(s["risk_counts"]), "Transactions": list(s["risk_counts"].values())})
        fig = px.bar(risk, x="Risk level", y="Transactions", color="Risk level", color_discrete_map=RISK_COLORS, text_auto=True)
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320, showlegend=False)
        st.plotly_chart(fig, width="stretch")
    risk_summary_cards(s["risk_counts"], s["total"])

    st.subheader("Fraud detection results")
    f1, f2 = st.columns(2)
    levels = f1.multiselect("Risk level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    preds = f2.multiselect("Prediction", ["Fraud", "Legitimate"], default=["Fraud", "Legitimate"])
    view = results[results[level_col].isin(levels) & results["Prediction"].isin(preds)]
    view = view.sort_values(score_col, ascending=False)
    st.caption(f"{len(view):,} transaction(s) match. Showing the {min(len(view), MAX_TABLE_ROWS):,} highest risk.")
    shown = view.head(MAX_TABLE_ROWS).rename_axis("Row").reset_index()
    lead = [c for c in ("Row", "Time", "Amount", "Fraud_Probability", "Prediction", "Risk_Score", "Risk_Level",
                        "Rule_Flags", "Rule_Score", "Combined_Score", "Combined_Level") if c in shown.columns]
    rest = [c for c in shown.columns if c not in lead]
    st.dataframe(shown[lead + rest], hide_index=True, width="stretch")

    d1, d2 = st.columns(2)
    # data is built only when the button is clicked (a 284k-row CSV takes ~10 s)
    d1.download_button("Download all results (CSV)", lambda: csv_bytes(results), "fraudguard_results.csv", "text/csv",
                       width="stretch", on_click="ignore")
    d2.download_button("Download filtered results (CSV)", lambda: csv_bytes(view), "fraudguard_filtered.csv", "text/csv",
                       width="stretch", on_click="ignore")

    st.subheader("Transaction investigation")
    if view.empty:
        st.info("No transactions match the current filters.")
        return
    candidates = view.head(MAX_TABLE_ROWS)
    row_id = st.selectbox(
        "Select a transaction (highest risk first)", candidates.index,
        format_func=lambda i: f"Row {i} | {candidates.at[i, 'Prediction']} | score {candidates.at[i, score_col]}",
    )
    show_transaction(results.loc[[row_id]], score_col, level_col)


def page_analysis() -> None:
    st.title("Transaction analysis")
    st.write("Upload a credit card transaction CSV with the columns `Time`, `V1`-`V28` and `Amount`. A `Class` column, if present, is ignored.")

    with st.expander("Settings"):
        threshold = st.slider("Fraud decision threshold", 0.05, 0.95, DEFAULT_THRESHOLD, 0.05,
                              help="A transaction is predicted as Fraud when its probability is at least this value.")
        use_rules = st.checkbox("Also apply rule-based checks (extension)",
                                help="Adds rule flags and a combined ML + rules score. The ML-only score is always kept.")
        amount_limit = st.number_input("High amount rule: flag amounts of at least", min_value=0.0, value=2000.0,
                                       step=100.0, disabled=not use_rules)

    upload = st.file_uploader("Choose your transaction CSV file", type=["csv"])
    use_sample = st.button("Or use the sample dataset (10,000 transactions)", disabled=upload is not None or not SAMPLE_CSV.exists())
    if use_sample:
        st.session_state["source"] = ("sample", SAMPLE_CSV.name)
    if upload is not None:
        st.session_state["source"] = ("upload", upload.name)
    source = st.session_state.get("source")
    if source is None:
        st.info("Upload a file to begin.")
        return
    if source[0] == "upload" and upload is None:  # upload was cleared
        st.session_state.pop("source", None)
        st.session_state.pop("results", None)
        st.info("Upload a file to begin.")
        return

    df = read_csv(SAMPLE_CSV if source[0] == "sample" else upload)
    if df is None:
        return
    st.success(f"Dataset loaded: {source[1]} ({len(df):,} transactions)")
    metric_cards([("Total transactions", len(df)), ("Dataset columns", len(df.columns))])
    st.markdown("**Preview of uploaded data**")
    st.dataframe(df.head(10), hide_index=True, width="stretch")

    if st.button("Run fraud detection", type="primary", width="stretch"):
        try:
            with st.spinner("Analysing transactions..."):
                res = predict(df, threshold)
                if use_rules:
                    res = add_rule_layer(res, amount_limit)
                st.session_state["results"] = (source, res)
        except DataValidationError as exc:
            st.session_state.pop("results", None)
            st.error("The dataset did not pass validation:")
            for msg in exc.errors:
                st.write(f"- {msg}")
            return
        except (FileNotFoundError, RuntimeError) as exc:
            st.error(str(exc))
            return
        st.success("Fraud detection completed successfully.")

    stored = st.session_state.get("results")
    if stored and stored[0] == source:
        show_results(stored[1])


def page_rules() -> None:
    st.title("Rule-based monitoring")
    st.write("Detect suspicious activity with predefined rules. Rules run on login logs or payment data, not on the credit card dataset.")
    st.warning("Extension module: tested on synthetic data only, not on real activity.")

    choice = st.selectbox("Activity type", list(RULE_SETS))
    cfg = RULE_SETS[choice]
    st.caption("Required columns: " + ", ".join(f"`{c}`" for c in cfg["columns"]))
    upload = st.file_uploader("Choose a CSV file", type=["csv"], key=f"rules_{choice}")
    use_sample = st.checkbox("Use the synthetic sample instead", value=upload is None and cfg["sample"].exists())
    if not use_sample and upload is None:
        st.info("Upload a file or use the sample.")
        return

    df = read_csv(cfg["sample"] if use_sample else upload)
    if df is None:
        return
    missing = [c for c in cfg["columns"] if c not in df.columns]
    if missing:
        st.error(f"Missing required columns: {', '.join(missing)}")
        return
    try:
        res = cfg["detect"](df)
    except Exception as exc:
        st.error(f"Could not apply the rules: {exc}")
        return

    flagged = res[res["Rule_Flags"] != ""]
    metric_cards([("Records analysed", len(res)), ("Records flagged", len(flagged)),
                  ("High risk", int((res["Rule_Risk_Level"] == "High").sum()))])
    if flagged.empty:
        st.success("No rules fired.")
        return
    rule_counts = flagged["Rule_Flags"].str.split(";").explode().value_counts().reset_index()
    rule_counts.columns = ["Rule", "Records"]
    fig = px.bar(rule_counts, x="Records", y="Rule", orientation="h", text_auto=True, color_discrete_sequence=["#2f6fdd"])
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=260)
    st.plotly_chart(fig, width="stretch")
    flagged = flagged.sort_values("Rule_Score", ascending=False)
    st.caption(f"Showing the {min(len(flagged), MAX_TABLE_ROWS):,} highest scoring flagged records.")
    st.dataframe(flagged.head(MAX_TABLE_ROWS), hide_index=True, width="stretch")
    st.download_button("Download flagged records (CSV)", csv_bytes(flagged), "fraudguard_rule_flags.csv", "text/csv")


def page_about() -> None:
    st.title("About FraudGuard AI")
    st.write(
        "FraudGuard AI is a web-based fraud detection and risk monitoring prototype. It uses a Random Forest "
        "model trained on the public Kaggle Credit Card Fraud Detection dataset to estimate the probability "
        "that each transaction is fraudulent, then converts it to a 0-100 risk score."
    )
    st.subheader("How it works")
    st.markdown(
        "1. Upload a CSV of transactions\n2. The data is validated (required columns, numeric values)\n"
        "3. The model predicts Fraud or Legitimate with a fraud probability\n"
        "4. Each transaction gets a risk score and a Low / Medium / High level\n"
        "5. Review results, filter, and download them"
    )
    st.subheader("Limitations")
    st.markdown(
        "- Decision-support only: it does not block transactions or replace a fraud investigator.\n"
        "- Trained on one public, anonymised dataset; results on other data may differ.\n"
        "- Batch analysis only (no real-time monitoring) and no data is stored.\n"
        "- Rule-based monitoring is an extension tested on synthetic data."
    )


# -------------------------------------------------------------------- main
PAGES = {"Dashboard": page_dashboard, "Transaction analysis": page_analysis,
         "Rule-based monitoring": page_rules, "About": page_about}

with st.sidebar:
    st.markdown("## 🛡️ FraudGuard AI")
    st.caption("Intelligent fraud monitoring")
    page = st.radio("Main menu", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.markdown("**Platform status**")
    try:
        load_model()
        st.success("Model loaded: Random Forest")
    except (FileNotFoundError, RuntimeError) as exc:
        st.error(str(exc))
    st.caption("Machine learning | Risk assessment")

PAGES[page]()
