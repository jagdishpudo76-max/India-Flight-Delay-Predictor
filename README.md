# ✈️ India Flight Delay Analysis & Real-Time ML Predictor

An end-to-end Big Data analytics and Machine Learning application that analyzes historical flight delay patterns (**150,000+ records**) across India and predicts real-time departure delay probability using a **Random Forest** model and **Live Weather APIs**.

## 🚀 Key Features

- **Exploratory Analytics Dashboard (Streamlit):**
  - Top KPI cards (Total Flights, Delayed Flights >15m, Delay Rate %, Avg Departure Delay).
  - Airline-wise delay rate and weather-wise average delay bar charts.
  - Top 10 most delayed routes table (filtered with a minimum flight threshold).
- **Live Real-Time Delay Predictor:**
  - Automatically fetches live weather (`Temperature`, `Humidity`, `Wind Speed`, `Rainfall`, `Weather Condition`) upon selecting an origin airport.
  - Same-airport selection guard (`Origin != Destination`) and a dynamic weather-adaptive airplane background UI.
  - Manual Weather Override option to simulate Rain, Fog, Cloudy, or Clear scenarios during demos and vivas.
  - Dual-API reliability (`wttr.in` primary + `Open-Meteo` fallback) with safe offline handling so the app never crashes without internet.

## 🛠️ Tech Stack

- **Big Data & Processing:** PySpark, Pandas, Parquet (`flights_processed.parquet`)
- **Machine Learning:** Scikit-learn, Joblib (`flight_delay_model.pkl` — 92.77% accuracy)
- **Dashboard & UI:** Streamlit, Custom Glassmorphism CSS
- **Live Weather Data:** `wttr.in` & [Open-Meteo Weather API](https://open-meteo.com "Open-Meteo Weather API") (no API key required)

## 📁 Project Structure

```text
Flight_delay _Analysis/
├── data/
│   └── processed/
│       └── flights_processed.parquet
├── models/
│   └── flight_delay_model.pkl
├── Src/
│   ├── etl_pipeline.py
│   ├── train_model.py
│   └── flight_photo.jpg
├── apps.py
├── Dashboard1.bat
├── requirements.txt
└── README.md
```

## ▶️ Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the dashboard:
   ```bash
   python -m streamlit run apps.py
   ```
   *(Or double-click `Dashboard1.bat` on Windows.)*
