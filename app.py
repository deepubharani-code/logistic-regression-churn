# =============================================================================
#  PHASE 5 (Deployment) -- production web app for the churn model.
#  Run from VS Code terminal:   streamlit run app.py
#  Loads the artifact saved by churn_logistic_crispmlq.py (pipeline + threshold).
# =============================================================================
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="Churn Risk Scorer", page_icon="📉")

@st.cache_resource
def load_artifact():
    return joblib.load("churn_model.joblib")     # {"pipeline": ..., "threshold": ...}

artifact = load_artifact()
model = artifact["pipeline"]
threshold = artifact["threshold"]

st.title("Telecom Churn Risk Scorer")
st.caption(f"Logistic regression, CRISP-ML(Q). Flags customers at risk "
           f"(decision threshold = {threshold}).")

col1, col2 = st.columns(2)
with col1:
    tenure_months = st.number_input("Tenure (months)", 0, 72, 4)
    monthly_charges = st.number_input("Monthly charges", 0.0, 200.0, 95.0, step=5.0)
    support_calls = st.number_input("Support calls (last quarter)", 0, 20, 5)
with col2:
    num_services = st.number_input("Number of services", 1, 10, 2)
    is_senior = st.selectbox("Senior citizen?", [0, 1], format_func=lambda v: "Yes" if v else "No")
    contract_type = st.selectbox("Contract type", ["Month-to-month", "One-year", "Two-year"])

if st.button("Score customer"):
    customer = pd.DataFrame([{
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "support_calls": support_calls,
        "num_services": num_services,
        "is_senior": is_senior,
        "contract_type": contract_type,
    }])
    p = float(model.predict_proba(customer)[0, 1])
    at_risk = p >= threshold
    st.metric("Churn probability", f"{p:.0%}")
    if at_risk:
        st.error(f"AT RISK — above the {threshold:.0%} threshold. Trigger retention offer.")
    else:
        st.success(f"Likely to stay — below the {threshold:.0%} threshold.")
    st.dataframe(customer)
