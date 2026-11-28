
import joblib
import pandas as pd

# Load trained model
model = joblib.load("rainfall_model.pkl")

print("===== RAINFALL PREDICTION SYSTEM =====")

# Take weather inputs
temperature = float(input("Enter Temperature: "))
humidity = float(input("Enter Humidity: "))
wind_speed = float(input("Enter Wind Speed: "))
cloud_cover = float(input("Enter Cloud Cover: "))
pressure = float(input("Enter Pressure: "))

# Prepare input data
weather_data = pd.DataFrame([{
    "Temperature": temperature,
    "Humidity": humidity,
    "Wind_Speed": wind_speed,
    "Cloud_Cover": cloud_cover,
    "Pressure": pressure
}])

# Make prediction
prediction = model.predict(weather_data)

print("\n===== PREDICTION RESULT =====")

if prediction[0] == "rain":
    print("It is likely to RAIN tomorrow! 🌧️")
else:
    print("It is likely to NOT RAIN tomorrow! ☀️")

