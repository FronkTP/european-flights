import streamlit as st

st.set_page_config(page_title="Global XAI Insights", layout="wide")

st.title("Global Explainable AI (XAI) Insights")
st.write(
    "Global SHAP explanations computed across 2,000 test itineraries from the"
    " LightGBM model."
)

st.subheader("1. Global Feature Importance (SHAP Beeswarm Summary)")
st.image(
    "asset/shap_summary.png",
    caption=(
        "Red/pink dots indicate higher feature values; blue dots indicate lower"
        " values. Categorical features (airline, cities) appear in grey."
    ),
    width='stretch',
)

st.divider()

st.subheader("2. Booking Lead Time Effect (`days_left` Dependence Plot)")
st.image(
    "assets/shap_dependence_days_left.png",
    caption=(
        "Shows how the number of days left until departure shifts the predicted"
        " fare above or below the baseline."
    ),
    width='stretch',
)