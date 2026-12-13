# European Flight Prediction and Analysis

European Flight Prediction and Analysis is an end-to-end visual analytics and Explainable AI (XAI) project designed to forecast European economy airfares and break down the exact euro drivers behind ticket prices. By combining a LightGBM regression model, SHAP feature attribution, an interactive 7-sheet Tableau workbook, and a multi-page Streamlit simulator, the project turns opaque airline dynamic pricing into transparent, actionable booking insights.

## Project Architecture

* **Machine Learning & Explainability (`LightGBM` + `SHAP`):**
  * Trained on `data/europe_flights_google_prices.csv` (`notebooks/analysis_and_modeling.ipynb`) across 10 core itinerary features (`airline`, `stops`, `source_city`, `destination_city`, `days_left`, `duration_hours`, and numeric day-of-week / daypart encodings), serialised to `models/flight_model.joblib`.
  * Uses `shap.TreeExplainer` to generate global feature importance rankings (`mean |SHAP|` in €), lead-time dependence curves (`assets/shap_dependence_days_left.png`), global summary plots (`assets/shap_summary.png`), and per-itinerary waterfall breakdowns.
* **Interactive Visual Analytics (`Tableau`):**
  * Packaged workbook (`tableau/European Flights Price.twbx` backed by `tableau/flights_tableau.csv`) featuring 7 interconnected worksheets: Lead-Time Price Curve, Carrier Pricing Landscape, Route Booking-Window Dumbbell Chart, European IATA Origin Map, Airline Price Distribution Plot, Daypart Heatmap, and Day-of-Week Heatmap.
* **Multi-Page Streamlit Application (`Overview.py` + `pages/`):**
  * `Overview.py`: Landing page and executive project summary.
  * `pages/1_Fare_Simulator.py`: Interactive flight builder with cascading country-to-IATA airport filtering, persistent session state, real-time LightGBM inference (`models/flight_model.joblib`), live SHAP waterfall visualisations, instant rule-based explanations, and an **OpenRouter LLM** integration with automatic multi-model fallback handling for free-tier rate limits (`HTTP 429`).
  * `pages/2_Global_XAI_Insights.py`: Global SHAP feature attribution and `days_left` dependence exploration.
  * `pages/3_EDA_Overview.py`: Exploratory data analysis across carriers, stops, and lead-time windows.

## Key Analytical Findings

### 1. Global Feature Impact Ranking (`Mean |SHAP|` in €)

Carrier selection and connection count outweigh all other factors, while booking lead time (`days_left`) acts as the primary temporal multiplier:

| **Rank** | **Feature**            | **Mean |SHAP| (€)** | **Influence Tier** |
| ---------------- | ------------------------------ | ---------------------------- | -------------------------- |
| 1             | `airline`               | €72.30                   | Primary Driver          |
| 2             | `stops`                 | €55.54                   | Primary Driver          |
| 3             | `destination_city`      | €41.85                   | Primary Driver          |
| 4             | `source_city`           | €41.67                   | Primary Driver          |
| 5             | `days_left`             | €38.10                   | Secondary Driver        |
| 6             | `duration_hours`        | €31.09                   | Secondary Driver        |
| 7             | `arrival_day_num`       | €19.20                   | Fine-Tuning Factor      |
| 8             | `arrival_daypart_num`   | €18.84                   | Fine-Tuning Factor      |
| 9             | `departure_day_num`     | €16.36                   | Fine-Tuning Factor      |
| 10            | `departure_daypart_num` | €13.25                   | Fine-Tuning Factor      |

### 2. Last-Minute Price Penalties (`1–7 Days` vs. `21+ Days` Out)

* **Carrier Surges:** Multi-carrier codeshares exhibit the steepest last-minute jumps, led by *Scandinavian Airlines + Brussels Airlines* ( **+€3,370.14 / +489.95%** ) and *Aegean + Scandinavian Airlines* ( **+€2,099.70 / +414.31%** ).
* **Route Surges:** Hub-to-hub and regional corridors see sharp increases inside the final week, including *Stavanger → Aberdeen* ( **+€1,925.42 / +87.66%** ), *London City → Nantes* ( **+€1,291.24 / +315.48%** ), and *Paris CDG → Hamburg* ( **+€800.96 / +319.06%** ).
* **Schedule Optimisation:** Same-day mid-week flights (Tuesday/Wednesday, ~€313–€316) and Night-to-Night connections (€274) offer the lowest average fares, whereas weekend-spanning trips (€2,134–€2,298) and Evening-to-Night connections (€751) command the highest averages.

## Repository Structure

```
va-european-flights-price-prediction/
├── .streamlit/
│   └── secrets.toml                                      # OpenRouter API key (ignored in git)
├── assets/
│   ├── eda_overview.png                                  # Exported EDA visual
│   ├── shap_dependence_days_left.png                     # Exported SHAP lead-time dependence plot
│   └── shap_summary.png                                  # Exported global SHAP beeswarm plot
├── data/
│   └── europe_flights_google_prices.csv                  # Raw European economy flight dataset
├── docs/
│   ├── Report European Airlines Price Analysis and....pdf # 3-page analytical project report
│   └── Slides European Airlines Price Analysis and....pdf # Project presentation slide deck
├── models/
│   └── flight_model.joblib                               # Serialized LightGBM model & metadata
├── notebooks/
│   └── analysis_and_modeling.ipynb                       # EDA, Q1/Q2 penalty analysis, LightGBM & SHAP training
├── pages/
│   ├── 1_Fare_Simulator.py                               # Live LightGBM + SHAP waterfall + LLM simulator
│   ├── 2_Global_XAI_Insights.py                          # Global SHAP feature impact & dependence plots
│   └── 3_EDA_Overview.py                                 # Exploratory data analysis views
├── tableau/
│   ├── European Flights Price.twbx                       # Packaged 7-sheet Tableau workbook
│   └── flights_tableau.csv                               # Cleaned dataset exported for Tableau Desktop
├── .gitignore
├── Overview.py                                           # Main Streamlit entry point
└── README.md

```

## Getting Started

### 1. Clone the Repository & Install Dependencies

```
git clone https://github.com/your-username/va-european-flights-price-prediction.git
cd va-european-flights-price-prediction
pip install streamlit pandas numpy scikit-learn lightgbm shap matplotlib joblib requests

```

### 2. Configure OpenRouter API Key (Optional for AI Travel Tips)

Create `.streamlit/secrets.toml` in the project root to enable LLM-powered fare explanations (the simulator will still run with instant rule-based explanations if no key is provided):

```
OPENROUTER_API_KEY = "your-openrouter-api-key-here"

```

### 3. Run the Streamlit Application

Launch the app from the project root using `python -m streamlit` to ensure your active Python environment is used:

```
python -m streamlit run Overview.py

```

### 4. Explore the Tableau Dashboard & Reports

* **Tableau Dashboard:** Open `tableau/European Flights Price.twbx` in **Tableau Desktop** or **Tableau Reader** to interact with the 7 worksheets, filter by European origin airport or carrier, and inspect route-level booking windows.
* **Report & Presentation:** View the compiled 3-page report and presentation slide deck inside the `docs/` folder.

## Traveler Takeaways

1. **Book 21+ Days Ahead:** Fares stabilise 30–50 days before departure; avoiding the final 7-day window prevents 87%–319% route surges.
2. **Prioritise Direct Low-Cost Carriers:** Non-stop point-to-point flights (e.g., easyJet, Vueling) eliminate multi-stop markups and codeshare price volatility.
3. **Target Off-Peak Windows:** Same-day Tuesday/Wednesday departures and Night-to-Night itineraries consistently yield the lowest average economy fares.
