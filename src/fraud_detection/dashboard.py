"""Fraud analyst dashboard. Run: streamlit run src/fraud_detection/dashboard.py"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from fraud_detection.api.app import load_model
from fraud_detection.config import PROJECT_ROOT
from fraud_detection.data.validate import FEATURES, TARGET
from fraud_detection.models.explain import explain_one

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.parquet"
REPORT_DIR = PROJECT_ROOT / "reports"


@st.cache_data
def load_test() -> pd.DataFrame:
    return pd.read_parquet(TEST_PATH).reset_index(drop=True)


@st.cache_data
def load_json(name: str) -> dict:
    return json.loads((REPORT_DIR / name).read_text(encoding="utf-8"))


st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")
st.title("Real-time fraud detection")
st.caption("LightGBM model, cost-based threshold, SHAP explanations")

model, threshold = load_model()
test = load_test()

tab_score, tab_perf, tab_drift = st.tabs(["Score a transaction", "Model performance", "Data drift"])

with tab_score:
    only_fraud = st.checkbox("Show only real frauds", value=True)
    pool = test[test[TARGET] == 1] if only_fraud else test
    idx = st.selectbox(
        "Transaction",
        pool.index,
        format_func=lambda i: f"#{i}  amount {test.loc[i, 'Amount']:.2f}",
    )
    row = test.loc[[idx], FEATURES]
    prob = float(model.predict_proba(row)[0, 1])
    flagged = prob >= threshold

    c1, c2, c3 = st.columns(3)
    c1.metric("Fraud probability", f"{prob:.1%}")
    c2.metric("Decision", "BLOCK" if flagged else "APPROVE")
    c3.metric("Actually fraud?", "Yes" if test.loc[idx, TARGET] == 1 else "No")
    st.caption(f"Cost-based threshold: {threshold:.3f}")

    st.subheader("Why? Top reasons (SHAP)")
    reasons = pd.DataFrame(explain_one(model, row, top_k=5))
    st.bar_chart(reasons.set_index("feature")["impact"])
    st.dataframe(reasons, hide_index=True)

with tab_perf:
    res = load_json("threshold_results.json")["results"]
    rows = {
        "Default cutoff 0.5": res["test_default_0.5"],
        "Cost-based cutoff": res["test_cost_based"],
    }
    table = pd.DataFrame(rows).T[["frauds_caught", "frauds_missed", "false_alarms", "cost"]]
    st.subheader("Test set (the final, untouched period)")
    st.dataframe(table)
    st.metric("Test PR-AUC", f"{res['test_cost_based']['pr_auc']:.3f}")

with tab_drift:
    drift = pd.DataFrame(load_json("drift_report.json")["test"])
    st.subheader("PSI per feature, training period vs test period")
    st.caption("Below 0.10 stable, 0.10 to 0.25 moderate, above 0.25 high")
    st.bar_chart(drift.set_index("feature")["psi"])
    st.dataframe(drift, hide_index=True)
