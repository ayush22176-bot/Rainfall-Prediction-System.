
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Rainfall Prediction",
    page_icon="🌧️",
    layout="wide"
)

# Find the folder containing app.py
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "rainfall_model.pkl"
DATA_PATH = BASE_DIR / "cleaned_rainfall.csv"

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        st.error(f"Model file not found: {MODEL_PATH}")
        st.stop()

    return joblib.load(MODEL_PATH)


# ---------------- LOAD DATASET ----------------

@st.cache_data
def load_data():
    if not DATA_PATH.is_file():
        st.error(f"Dataset file not found: {DATA_PATH}")
        st.stop()

    return pd.read_csv(DATA_PATH)


model = load_model()
data = load_data()

# Check required columns
required_columns = [
    "Temperature",
    "Humidity",
    "Wind_Speed",
    "Cloud_Cover",
    "Pressure",
    "Rain"
]

missing_columns = [
    col for col in required_columns if col not in data.columns
]

if missing_columns:
    st.error(f"Missing dataset columns: {missing_columns}")
    st.stop()

# ---------------- MAIN HEADING ----------------

st.title("🌧️ Rainfall Prediction System")

st.write(
    "Predict rainfall using Machine Learning "
    "and explore weather data through graphs."
)

st.divider()

# ---------------- PREDICTION SECTION ----------------

st.header("🌦️ Predict Rainfall")

with st.form("rainfall_form"):

    col1, col2 = st.columns(2)

    with col1:
        temperature = st.number_input(
            "Temperature (°C)", value=25.0
        )

        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0
        )

        wind_speed = st.number_input(
            "Wind Speed",
            min_value=0.0,
            value=10.0
        )

    with col2:
        cloud_cover = st.number_input(
            "Cloud Cover (%)",
            min_value=0.0,
            max_value=100.0,
            value=50.0
        )

        pressure = st.number_input(
            "Pressure",
            min_value=0.0,
            value=1010.0
        )

    submit = st.form_submit_button("Predict Rainfall")

if submit:

    weather_data = pd.DataFrame([{
        "Temperature": temperature,
        "Humidity": humidity,
        "Wind_Speed": wind_speed,
        "Cloud_Cover": cloud_cover,
        "Pressure": pressure
    }])

    prediction = model.predict(weather_data)[0]

    st.subheader("Prediction Result")

    if prediction == "rain":
        st.error("🌧️ Rain is likely!")
    else:
        st.success("☀️ Rain is not likely!")

st.divider()

# ---------------- WEATHER GRAPHS ----------------

st.header("📊 Weather Data Analysis")

st.write(
    "Explore patterns and statistics from your rainfall dataset."
)

# Graph 1: Rainfall Distribution

st.subheader("1. Rainfall Distribution")

rain_counts = data["Rain"].value_counts()

st.bar_chart(rain_counts)

# Graph 2: Temperature vs Humidity

st.subheader("2. Temperature vs Humidity")

st.scatter_chart(
    data,
    x="Temperature",
    y="Humidity",
    color="Rain"
)

# Graph 3: Weather Conditions

st.subheader("3. Weather Conditions by Rainfall")

weather_average = data.groupby("Rain")[
    ["Wind_Speed", "Cloud_Cover"]
].mean()

st.bar_chart(weather_average)

# ---------------- MODEL PERFORMANCE ----------------

st.subheader("4. Machine Learning Model Performance")

X = data[
    [
        "Temperature",
        "Humidity",
        "Wind_Speed",
        "Cloud_Cover",
        "Pressure"
    ]
]

y = data["Rain"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    pos_label="rain",
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    pos_label="rain",
    zero_division=0
)

col1, col2, col3 = st.columns(3)

col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("Precision", f"{precision * 100:.2f}%")
col3.metric("Recall", f"{recall * 100:.2f}%")

# Performance Graph

performance = pd.DataFrame({
    "Score": [accuracy, precision, recall]
}, index=["Accuracy", "Precision", "Recall"])

st.bar_chart(performance)

# Confusion Matrix

st.subheader("Confusion Matrix")

cm = confusion_matrix(
    y_test,
    predictions,
    labels=["no rain", "rain"]
)

cm_data = pd.DataFrame(
    cm,
    index=["Actual No Rain", "Actual Rain"],
    columns=["Predicted No Rain", "Predicted Rain"]
)

st.dataframe(cm_data, use_container_width=True)

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Created by Ayush | B.Tech CSE (AI/ML). "
    "Educational Machine Learning project. "
    "This is not a live weather forecasting service."
)