import streamlit as st

st.set_page_config(page_title="EDA Overview", layout="wide")

st.title("Exploratory Data Analysis (EDA)")
st.write(
    "Key macro trends observed in the European Flight Prices and Itineraries"
    " (2026) dataset."
)

st.image(
    "assets/eda_overview.png",
    caption=(
        "Left: Average ticket price vs. days left until departure. Right: Top"
        " 15 airlines by average ticket price."
    ),
    use_container_width=True,
)