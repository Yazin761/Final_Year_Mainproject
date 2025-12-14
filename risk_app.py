# app.py
import streamlit as st
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Smart Crowd Guardian", layout="wide")
st.title("Smart Crowd Guardian — Risk Prediction (Software Prototype)")

model_path = Path("models/risk_model.pkl")
if not model_path.exists():
    st.error("Model not found. Run train_model.py first.")
    st.stop()

model = joblib.load(model_path)
risk_label_map = {0: "Safe", 1: "Caution", 2: "High Risk"}

st.sidebar.header("Input Parameters (Simulated)")
headcount = st.sidebar.slider("Total Headcount", 0, 80, 20)
child_count = st.sidebar.slider("Child Count", 0, headcount, 5)
adult_count = headcount - child_count
temperature = st.sidebar.slider("Temperature (°C)", 20.0, 45.0, 32.0)
humidity = st.sidebar.slider("Humidity (%)", 20.0, 100.0, 60.0)
co2 = st.sidebar.slider("CO₂ (ppm)", 400.0, 2000.0, 900.0)
sound_level = st.sidebar.slider("Sound Level (dB)", 40.0, 120.0, 70.0)
time_of_day = st.sidebar.selectbox("Time of Day", options=[0,1,2,3],
                                   format_func=lambda x: ["Morning","Afternoon","Evening","Night"][x])
weekday = st.sidebar.selectbox("Weekday?", options=[0,1], format_func=lambda x: "Weekend" if x==0 else "Weekday")

if st.sidebar.button("Predict Risk"):
    features = np.array([[headcount, child_count, adult_count,
                          temperature, humidity, co2, sound_level,
                          time_of_day, weekday]])
    pred = int(model.predict(features)[0])
    risk_text = risk_label_map[pred]
    st.subheader("Prediction Result")
    st.metric("Risk Level", risk_text)
    if pred == 0:
        st.success("Environment is safe.")
    elif pred == 1:
        st.warning("Caution: conditions are getting risky.")
    else:
        st.error("High Risk! Immediate action required.")
