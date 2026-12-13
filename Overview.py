import streamlit as st

st.set_page_config(
    page_title="European Flight Price XAI",
    layout="wide",
)

st.title("European Flight Price Prediction & Explainability (XAI)")
st.markdown(
    """
    Welcome to the interactive companion app for our **Visual Analytics** final project. 
    This application pairs a **LightGBM** regression model with **SHAP (SHapley Additive exPlanations)** 
    to forecast European economy airfares and explain the exact factors driving ticket prices.
    """
)

st.divider()

col1, col2, col3 = st.columns(3)
with col1:
  st.subheader("1. Fare Simulator")
  st.write(
      "Configure a custom European itinerary (airline, route, stops, timing,"
      " and booking lead time) to get a live price prediction and a **SHAP"
      " Waterfall** breakdown."
  )
with col2:
  st.subheader("2. Global XAI Insights")
  st.write(
      "Explore which features matter most across the entire dataset using"
      " **SHAP Summary** and **Lead-Time Dependence** plots."
  )
with col3:
  st.subheader("3. EDA Overview")
  st.write(
      "Review exploratory trends across airlines and booking windows from the"
      " 2026 European Flight Prices dataset."
  )

st.info("Select a page from the sidebar to get started.")