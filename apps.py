import os
import joblib
import requests
import pandas as pd
import streamlit as st

st.set_page_config(page_title="India Flight Delay Analytics & Predictor", layout="wide")

# DYNAMIC FILE PATHS & AIRPORT COORDINATES
base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, "data", "processed", "flights_processed.parquet")
model_path = os.path.join(base_dir, "models", "flight_delay_model.pkl")

# Indian Airports Coordinates for Live Weather API
AIRPORT_COORDS = {
    "DEL": (28.5562, 77.1000),  # Delhi
    "BOM": (19.0896, 72.8656),  # Mumbai
    "BLR": (13.1986, 77.7066),  # Bengaluru
    "HYD": (17.2403, 78.4294),  # Hyderabad
    "CCU": (22.6547, 88.4467),  # Kolkata
    "MAA": (12.9941, 80.1709),  # Chennai
    "AMD": (23.0734, 72.6266),  # Ahmedabad
    "PNQ": (18.5822, 73.9197),  # Pune
    "GOI": (15.3808, 73.8314),  # Goa
    "JAI": (26.8242, 75.8122),  # Jaipur
    "LKO": (26.7606, 80.8893),  # Lucknow
    "COK": (10.1520, 76.4019),  # Kochi
    "GAU": (26.1061, 91.5859),  # Guwahati
    "BBI": (20.2444, 85.8178),  # Bhubaneswar
    "AGR": (27.1558, 77.9609),  # Agra
    "RPR": (21.1804, 81.7388),  # Raipur
}

#  CACHED DATA & ML MODEL LOADERS
@st.cache_data
def load_data():
    return pd.read_parquet(data_path)

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

@st.cache_resource
def load_model():
    try:
        return joblib.load(model_path)
    except Exception:
        pdf = load_data()
        cat_cols = ["Airline", "Origin_Airport", "Destination_Airport", "Time_of_Day", "Weather"]
        num_cols = [
            "Scheduled_Departure_Hour", "Day_of_Week", "Month", "Is_Weekend", "Peak_Hour",
            "Temperature_C", "Humidity_pct", "Wind_Speed_kmh", "Visibility_km", "Rainfall_mm",
            "Origin_Congestion_Index", "Previous_Flight_Delay_Minutes", "Turnaround_Risk_Index"
        ]
        preprocessor = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ])
        clf = Pipeline([
            ("prep", preprocessor),
            ("rf", RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)),
        ])
        clf.fit(pdf[cat_cols + num_cols], pdf["Is_Delayed"])
        return clf

#  LIVE INTERNET WEATHER API (DUAL-SOURCE WITH FALLBACK)
@st.cache_data(ttl=600)
def fetch_live_weather(airport_code):
    city_map = {
        "DEL": "Delhi", "BOM": "Mumbai", "BLR": "Bengaluru", "HYD": "Hyderabad",
        "CCU": "Kolkata", "MAA": "Chennai", "AMD": "Ahmedabad", "PNQ": "Pune",
        "GOI": "Goa", "JAI": "Jaipur", "LKO": "Lucknow", "COK": "Kochi",
        "GAU": "Guwahati", "BBI": "Bhubaneswar", "AGR": "Agra", "RPR": "Raipur",
    }
    city = city_map.get(airport_code, "Delhi")
    lat, lon = AIRPORT_COORDS.get(airport_code, (28.5562, 77.1000))
    P = "https" + chr(58) + "//"

    # 1. Primary Fast API: wttr.in
    try:
        wttr_url = P + "wttr.in/" + city + "?format=j1"
        res = requests.get(wttr_url, timeout=10, headers={"User-Agent": "Mozilla/5.0"}).json()
        curr = res["current_condition"][0]
        temp = float(curr.get("temp_C", 28.0))
        humidity = float(curr.get("humidity", 65.0))
        wind = float(curr.get("windspeedKmph", 12.0))
        rain = float(curr.get("precipMM", 0.0))
        desc = curr["weatherDesc"][0]["value"].lower()

        if rain > 0 or any(w in desc for w in ["rain", "drizzle", "shower", "storm"]):
            condition = "Rain"
        elif any(w in desc for w in ["fog", "mist", "haze", "smoke"]):
            condition = "Fog"
        elif any(w in desc for w in ["cloud", "overcast"]):
            condition = "Cloudy"
        else:
            condition = "Clear"

        return {
            "status": "Live",
            "temp": temp,
            "humidity": humidity,
            "wind": wind,
            "rain": rain,
            "condition": condition,
        }
    except Exception:
        pass

    # 2. Backup API: Open-Meteo
    try:
        host = "api." + "open-meteo" + ".com"
        om_url = f"https://{host}/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,rain,weather_code,wind_speed_10m"

        res = requests.get(om_url, timeout=10).json()
        curr = res["current"]
        temp = float(curr.get("temperature_2m", 28.0))
        humidity = float(curr.get("relative_humidity_2m", 65.0))
        wind = float(curr.get("wind_speed_10m", 12.0))
        rain = float(curr.get("rain", 0.0))
        w_code = int(curr.get("weather_code", 0))

        condition = "Rain" if (rain > 0 or w_code >= 51) else ("Fog" if w_code in [45, 48] else ("Cloudy" if w_code in [1, 2, 3] else "Clear"))
        return {"status": "Live", "temp": temp, "humidity": humidity, "wind": wind, "rain": rain, "condition": condition}
    except Exception as e:
        return {
            "status": f"Offline ({type(e).__name__})",
            "temp": 28.0,
            "humidity": 65.0,
            "wind": 12.0,
            "rain": 0.0,
            "condition": "Clear",
        }

#  LOAD DATA & ML MODEL
df = load_data()
model = load_model()
import base64

#  DYNAMIC BACKGROUND & WEATHER-BASED UI
def apply_dynamic_weather_ui(weather_cond):
    overlays = {
        "Clear": "linear-gradient(rgba(10, 35, 70, 0.48), rgba(15, 23, 42, 0.65))",
        "Cloudy": "linear-gradient(rgba(45, 55, 72, 0.66), rgba(26, 32, 44, 0.76))",
        "Rain": "linear-gradient(rgba(12, 25, 48, 0.76), rgba(8, 15, 30, 0.86))",
        "Fog": "linear-gradient(rgba(100, 116, 139, 0.62), rgba(30, 41, 59, 0.78))",
    }
    bg_gradient = overlays.get(weather_cond, overlays["Clear"])
    plane_path = os.path.join(base_dir, "Src", "flight_photo.jpg")

    if os.path.exists(plane_path):
        encoded = base64.b64encode(open(plane_path, "rb").read()).decode()
        bg_css = f'background-image: {bg_gradient}, url("data:image/jpeg;base64,{encoded}");'
    else:
        bg_css = f'background: {bg_gradient};'

    st.markdown(
        f"""
        <style>
        .stApp {{
            {bg_css}
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            transition: all 0.5s ease-in-out;
        }}
        [data-testid="stHeader"] {{ background: rgba(0,0,0,0); }}
        [data-testid="stSidebar"] {{
            background-color: rgba(15, 23, 42, 0.82);
            backdrop-filter: blur(8px);
        }}
        div[data-testid="stMetric"] {{
            background-color: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.22);
            padding: 15px;
            border-radius: 12px;
            backdrop-filter: blur(10px);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# Sidebar Filters
st.title("✈️ India Flight Delay Analysis & Real-Time ML Predictor")
st.markdown("End-to-End Big Data (**PySpark**) + Machine Learning (**Random Forest**) + **Live Weather API**")

st.sidebar.header("Filter Historical Flights")
selected_airline = st.sidebar.multiselect(
    "Select Airline",
    sorted(df["Airline"].unique()),
    default=sorted(df["Airline"].unique()),
)
selected_tod = st.sidebar.multiselect(
    "Time of Day",
    sorted(df["Time_of_Day"].unique()),
    default=sorted(df["Time_of_Day"].unique()),
)

filtered_df = df[(df["Airline"].isin(selected_airline)) & (df["Time_of_Day"].isin(selected_tod))]

# Top KPI Cards
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Flights", f"{len(filtered_df):,}")
col2.metric("Delayed Flights (>15m)", f"{int(filtered_df['Is_Delayed'].sum()):,}")
col3.metric("Delay Rate (%)", f"{filtered_df['Is_Delayed'].mean() * 100:.2f}%")
col4.metric("Avg Departure Delay", f"{filtered_df['Departure_Delay'].mean():.2f} mins")

st.divider()

# DASHBOARD TABS: Exploratory Ananytics & Live Predictor
tab1, tab2 = st.tabs(["📊 Exploratory Analytics", "🤖 Live Real-Time Delay Predictor"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Delay Rate (%) by Airline")
        airline_chart = filtered_df.groupby("Airline")["Is_Delayed"].mean().mul(100).sort_values(ascending=False)
        st.bar_chart(airline_chart)

    with c2:
        st.subheader("Avg Delay (Mins) by Weather")
        weather_chart = filtered_df.groupby("Weather")["Departure_Delay"].mean().sort_values(ascending=False)
        st.bar_chart(weather_chart)

    st.subheader("Top 10 Most Delayed Routes")
    route_stats = (
        filtered_df.groupby("Route")
        .agg(
            Flights=("Is_Delayed", "count"),
            Delay_Rate_Pct=("Is_Delayed", lambda x: round(x.mean() * 100, 2)),
            Avg_Delay_Mins=("Departure_Delay", lambda x: round(x.mean(), 2)),
        )
        .query("Flights >= 50")
        .sort_values("Avg_Delay_Mins", ascending=False)
        .head(10)
    )
    st.dataframe(route_stats, width="stretch")

# Live Prediction Tab 
with tab2:
    st.subheader("Live Airport Weather & Flight Delay Risk Predictor")

    p1, p2, p3 = st.columns(3)
    airline = p1.selectbox("Airline", sorted(df["Airline"].unique()))
    airports_list = sorted(df["Origin_Airport"].unique())
    origin = p2.selectbox("Origin Airport", airports_list, index=airports_list.index("DEL") if "DEL" in airports_list else 0)
    dest_options = [a for a in airports_list if a != origin]
    dest = p3.selectbox("Destination Airport", dest_options)

    live_w = fetch_live_weather(origin)
    st.info(
        f"🌐 **Live Weather at {origin} ({live_w['status']}):** "
        f"**{live_w['condition']}** | Temp: **{live_w['temp']}°C** | "
        f"Humidity: **{live_w['humidity']}%** | Wind: **{live_w['wind']} km/h** | Rain: **{live_w['rain']} mm**"
    )

    p4, p5, p6 = st.columns(3)
    dep_hour = p4.slider("Scheduled Departure Hour", 0, 23, 18)
    prev_delay = p5.number_input("Previous Flight Delay (mins)", 0, 300, 20)
    congestion = p6.slider("Origin Congestion Index", 0.0, 10.0, 6.0)

    p7, p8 = st.columns(2)
    turnaround = p7.slider("Turnaround Risk Index", 0.0, 10.0, 5.0)
    use_live_weather = p8.checkbox("Use Live Internet Weather for Prediction", value=True)

    if use_live_weather:
        weather_cond = live_w["condition"]
        temp_val = live_w["temp"]
        hum_val = live_w["humidity"]
        wind_val = live_w["wind"]
        rain_val = live_w["rain"]
    else:
        weather_cond = st.selectbox("Manual Weather Override", sorted(df["Weather"].unique()))
        temp_val, hum_val, wind_val, rain_val = 30.0, 70.0, 15.0, 0.0
    apply_dynamic_weather_ui(weather_cond)

    tod = (
        "Morning" if 5 <= dep_hour < 12 else
        ("Afternoon" if 12 <= dep_hour < 17 else
         ("Evening" if 17 <= dep_hour < 21 else "Night"))
    )

    if st.button("Predict Real-Time Delay Status"):
        input_data = pd.DataFrame([{
            "Airline": airline,
            "Origin_Airport": origin,
            "Destination_Airport": dest,
            "Time_of_Day": tod,
            "Weather": weather_cond,
            "Scheduled_Departure_Hour": dep_hour,
            "Day_of_Week": 3,
            "Month": 7,
            "Is_Weekend": 0,
            "Peak_Hour": 1 if dep_hour in [7, 8, 9, 17, 18, 19, 20] else 0,
            "Temperature_C": temp_val,
            "Humidity_pct": hum_val,
            "Wind_Speed_kmh": wind_val,
            "Visibility_km": 3.0 if weather_cond in ["Fog", "Rain"] else 8.0,
            "Rainfall_mm": rain_val,
            "Origin_Congestion_Index": congestion,
            "Previous_Flight_Delay_Minutes": prev_delay,
            "Turnaround_Risk_Index": turnaround,
        }])

        pred = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1] * 100

        if pred == 1:
            st.error(f"⚠️ High Risk of Delay for {airline} ({origin} → {dest})! (Delay Probability: **{prob:.1f}%**)")
        else:
            st.success(f"✅ Flight Likely On-Time for {airline} ({origin} → {dest})! (Delay Probability: **{prob:.1f}%**)")
