
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Bike Sharing Demand Prediction",
    page_icon="🚲",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(BASE / "bike_model.pkl")

model = load_model()

st.title("🚲 Bike Sharing Demand Prediction")
st.write("Machine Learning-Based Bike Rental Prediction System")

st.sidebar.header("Input Parameters")

season = st.sidebar.selectbox(
    "Season", [1, 2, 3, 4],
    format_func=lambda x: {
        1: "Spring", 2: "Summer",
        3: "Fall", 4: "Winter"
    }[x]
)

yr = st.sidebar.selectbox("Year", [0, 1],
    format_func=lambda x: str(2011 + x))

mnth = st.sidebar.slider("Month", 1, 12, 6)
hr = st.sidebar.slider("Hour", 0, 23, 17)

holiday = st.sidebar.selectbox("Holiday", [0, 1])
weekday = st.sidebar.selectbox("Weekday (0 = Sunday)", list(range(7)))
workingday = st.sidebar.selectbox("Working Day", [0, 1])

weathersit = st.sidebar.selectbox(
    "Weather", [1, 2, 3, 4],
    format_func=lambda x: {
        1: "Clear",
        2: "Cloudy / Mist",
        3: "Light Rain / Snow",
        4: "Heavy Rain / Snow"
    }[x]
)

temp = st.sidebar.slider(
    "Temperature (normalized)", 0.0, 1.0, 0.6
)

atemp = st.sidebar.slider(
    "Feels Like Temperature (normalized)", 0.0, 1.0, 0.6
)

hum = st.sidebar.slider(
    "Humidity", 0.0, 1.0, 0.5
)

windspeed = st.sidebar.slider(
    "Wind Speed (normalized)", 0.0, 1.0, 0.2
)

input_data = pd.DataFrame([{
    "season": season,
    "yr": yr,
    "mnth": mnth,
    "hr": hr,
    "holiday": holiday,
    "weekday": weekday,
    "workingday": workingday,
    "weathersit": weathersit,
    "temp": temp,
    "atemp": atemp,
    "hum": hum,
    "windspeed": windspeed
}])

st.header("Demand Prediction")

if st.button("Predict Bike Demand", type="primary"):
    prediction = model.predict(input_data)[0]

    st.metric(
        "Predicted Bike Rentals per Hour",
        f"{max(0, round(prediction))} bikes"
    )

    st.success("Prediction completed successfully!")

st.divider()

st.header("Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric("MAE", "44.99")
c2.metric("RMSE", "69.56")
c3.metric("R² Score", "0.9005")

st.divider()

st.header("Data Visualization")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Actual vs Predicted")
    st.image(str(BASE / "actual_vs_predicted.png"))

    st.subheader("Hourly Rental Demand")
    st.image(str(BASE / "hourly_demand.png"))

with col2:
    st.subheader("Feature Importance")
    st.image(str(BASE / "feature_importance.png"))

    st.subheader("Error Distribution")
    st.image(str(BASE / "error_distribution.png"))

st.divider()

st.caption("Bike Sharing Demand Prediction | Machine Learning Project")
