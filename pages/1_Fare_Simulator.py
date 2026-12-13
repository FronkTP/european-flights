import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="Fare Simulator & Local XAI", layout="wide")


@st.cache_resource
def load_artifacts():
    data = joblib.load("models/flight_model.joblib")
    explainer = shap.TreeExplainer(data["model"])
    return data, explainer


artifacts, explainer = load_artifacts()
model = artifacts["model"]
cats = artifacts["categories"]
features = artifacts["features"]
cat_cols = artifacts["cat_cols"]
routes = artifacts["route_lookup"]

day_map = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}

daypart_map = {
    "Early Morning": 0,
    "Morning": 1,
    "Afternoon": 2,
    "Evening": 3,
    "Night": 4,
}

if "saved" not in st.session_state:
    st.session_state["saved"] = {
        "stops": 0,
        "duration_hours": 2.5,
        "days_left": 14,
    }

saved = st.session_state["saved"]


def get_index(options, key):
    val = saved.get(key)
    return options.index(val) if val in options else 0


st.title("Fare Simulator & Local XAI")
st.write(
    "Search by country and airport code to configure an itinerary, then inspect"
    " the predicted price and SHAP breakdown."
)

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Configure Itinerary")

    # 1. Origin: Country -> Airport (City)
    src_countries = sorted(routes["source_country"].unique())
    src_country = st.selectbox(
        "Source Country",
        src_countries,
        index=get_index(src_countries, "src_country"),
    )
    saved["src_country"] = src_country

    src_filtered = routes[routes["source_country"] == src_country]
    src_options = (
        src_filtered[["source_airport", "source_city"]]
        .drop_duplicates()
        .sort_values("source_airport")
    )
    src_labels = [
        f"{row.source_airport} - {row.source_city}"
        for row in src_options.itertuples()
    ]
    selected_src = st.selectbox(
        "Source Airport / City",
        src_labels,
        index=get_index(src_labels, "selected_src"),
    )
    saved["selected_src"] = selected_src
    src_airport, source = selected_src.split(" - ", 1)

    # 2. Destination: Country -> Airport (City)
    dest_filtered_by_src = src_filtered[
        src_filtered["source_airport"] == src_airport
    ]
    dest_countries = sorted(dest_filtered_by_src["destination_country"].unique())
    dest_country = st.selectbox(
        "Destination Country",
        dest_countries,
        index=get_index(dest_countries, "dest_country"),
    )
    saved["dest_country"] = dest_country

    dest_filtered = dest_filtered_by_src[
        dest_filtered_by_src["destination_country"] == dest_country
    ]
    dest_options = (
        dest_filtered[["destination_airport", "destination_city"]]
        .drop_duplicates()
        .sort_values("destination_airport")
    )
    dest_labels = [
        f"{row.destination_airport} - {row.destination_city}"
        for row in dest_options.itertuples()
    ]
    selected_dest = st.selectbox(
        "Destination Airport / City",
        dest_labels,
        index=get_index(dest_labels, "selected_dest"),
    )
    saved["selected_dest"] = selected_dest
    dest_airport, dest = selected_dest.split(" - ", 1)

    # 3. Airline
    valid_airlines = sorted(
        dest_filtered[dest_filtered["destination_airport"] == dest_airport][
            "airline"
        ].unique()
    )
    airline = st.selectbox(
        "Airline",
        valid_airlines,
        index=get_index(valid_airlines, "airline"),
    )
    saved["airline"] = airline

    days_list = list(day_map.keys())
    dayparts_list = list(daypart_map.keys())

    c1, c2 = st.columns(2)
    with c1:
        dep_day = st.selectbox(
            "Departure Day", days_list, index=get_index(days_list, "dep_day")
        )
        dep_pod = st.selectbox(
            "Departure Time",
            dayparts_list,
            index=get_index(dayparts_list, "dep_pod"),
        )
    with c2:
        arr_day = st.selectbox(
            "Arrival Day", days_list, index=get_index(days_list, "arr_day")
        )
        arr_pod = st.selectbox(
            "Arrival Time", dayparts_list, index=get_index(dayparts_list, "arr_pod")
        )

    saved["dep_day"] = dep_day
    saved["dep_pod"] = dep_pod
    saved["arr_day"] = arr_day
    saved["arr_pod"] = arr_pod

    stops = st.slider("Number of Stops", 0, 3, saved["stops"])
    duration_hours = st.slider(
        "Duration (hours)", 0.5, 15.0, saved["duration_hours"], step=0.25
    )
    days_left = st.slider(
        "Days Left Until Departure", 1, 60, saved["days_left"]
    )

    saved["stops"] = stops
    saved["duration_hours"] = duration_hours
    saved["days_left"] = days_left

with col2:
    row_dict = {
        "airline": airline,
        "source_city": source,
        "destination_city": dest,
        "stops": stops,
        "duration_hours": duration_hours,
        "days_left": days_left,
        "departure_day_num": day_map[dep_day],
        "arrival_day_num": day_map[arr_day],
        "departure_daypart_num": daypart_map[dep_pod],
        "arrival_daypart_num": daypart_map[arr_pod],
    }

    input_df = pd.DataFrame([row_dict])[features]
    for col in cat_cols:
        input_df[col] = pd.Categorical(input_df[col], categories=cats[col])

    pred_price = model.predict(input_df)[0]
    st.metric(
        label=f"Predicted Price ({src_airport} → {dest_airport})",
        value=f"€{max(0, pred_price):.2f}",
    )

    st.subheader("Why this price? (SHAP Waterfall Breakdown)")
    shap_exp = explainer(input_df)
    fig, ax = plt.subplots(figsize=(8, 4))
    shap.plots.waterfall(shap_exp[0], show=False)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Fare Explanation")

    shap_vals = shap_exp[0].values
    base_val = shap_exp[0].base_values
    if hasattr(base_val, "__len__"):
        base_val = base_val[0]

    impacts = sorted(
        zip(features, input_df.iloc[0].values, shap_vals),
        key=lambda x: abs(x[2]),
        reverse=True,
    )

    # 1. Instant Rule-Based Summary
    up_drivers = [
        f"**{name}** ({val}) adds **+€{s:.2f}**"
        for name, val, s in impacts
        if s > 1
    ][:2]
    down_drivers = [
        f"**{name}** ({val}) saves **-€{abs(s):.2f}**"
        for name, val, s in impacts
        if s < -1
    ][:2]

    explanation = (
        f"Starting from the dataset average of **€{base_val:.2f}**, this"
        f" itinerary is predicted at **€{max(0, pred_price):.2f}**. "
    )
    if up_drivers:
        explanation += (
            "The main factors pushing the price up are "
            + " and ".join(up_drivers)
            + ". "
        )
    if down_drivers:
        explanation += "On the other hand, " + " and ".join(down_drivers) + "."

    st.info(explanation)

    # 2. Optional OpenRouter LLM Deeper Insight
    if st.button("Generate Deeper AI Analysis"):
        api_key = st.secrets.get("OPENROUTER_API_KEY") or os.environ.get(
            "OPENROUTER_API_KEY"
        )
        if not api_key:
            st.warning(
                "Missing `OPENROUTER_API_KEY` in `.streamlit/secrets.toml` or"
                " environment variables."
            )
        else:
            try:
                client = OpenAI(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=api_key,
                )
                top_drivers = ", ".join(
                    [f"{name}={val} ({s:+.2f}€)" for name, val, s in impacts[:5]]
                )
                prompt = (
                    "Explain this European flight price prediction in 5 concise"
                    " sentences for a traveler, including one actionable tip to lower"
                    f" the fare. Route: {src_airport} to {dest_airport} on {airline}."
                    f" Predicted Price: €{max(0, pred_price):.2f} (Dataset Baseline:"
                    f" €{base_val:.2f}). Top SHAP price drivers: {top_drivers}."
                )
                with st.spinner("Analyzing fare drivers with AI..."):
                    resp = client.chat.completions.create(
                        model="openrouter/free",
                        messages=[{"role": "user", "content": prompt}],
                    )
                    st.success(resp.choices[0].message.content)
            except Exception as e:
                st.error(f"OpenRouter request failed: {e}")