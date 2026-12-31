"""Optional Streamlit version for the original deployment."""
import streamlit as st
from fastapi import Response
from backend.api import Customer, S, score

st.set_page_config(page_title="GulfSignal | Churn research")
st.title("GulfSignal")
st.caption("Customer research · Sample model only · No GCC carrier records")
row = {
    "tenure": st.number_input("Tenure (months)", 0, 72, 6),
    "MonthlyCharges": st.number_input("Monthly charges", 0., 120., 88.),
    "TotalCharges": st.number_input("Total charges", 0., 9000., 528.),
}
for field, choices in S["levels"].items():
    if field in {"OnlineSecurity", "TechSupport"}:
        choices = [x for x in choices if (x == "No internet service") == (row["InternetService"] == "No")]
    row[field] = st.selectbox(field, choices, format_func=lambda v: {"0":"No","1":"Yes"}.get(v,v))
if st.button("Predict Churn"):
    result = score(Customer(**row), Response())
    st.metric("Sample churn score", f"{result['score']:.1%}")
    st.write("Exploratory cluster", result["cluster"])
