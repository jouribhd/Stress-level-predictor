import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ----------------------------
# Load saved objects
# ----------------------------
with open("models/stress_model.sav", "rb") as f:
    model = pickle.load(f)

with open("models/stress_scaler.sav", "rb") as f:
    scaler = pickle.load(f)

with open("models/feature_names.sav", "rb") as f:
    feature_names = pickle.load(f)

with open("models/stress_label_encoder.sav", "rb") as f:
    le = pickle.load(f)

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Student Stress Predictor", layout="wide")
st.title("🎓 Student Stress Level Predictor")

# Input fields
age_hours_col1, age_hours_col2, age_hours_col3 = st.columns(3)

with age_hours_col1:
    study_hours = st.number_input("Study Hours Per Day", min_value=0.0, max_value=16.0, value=6.0, step=0.1)
    screen_time = st.number_input("Screen Time Hours Per Day", min_value=0.0, max_value=16.0, value=3.0, step=0.1)

with age_hours_col2:
    sleep_hours = st.number_input("Sleep Hours Per Day", min_value=0.0, max_value=16.0, value=8.0, step=0.1)
    social_hours = st.number_input("Social Hours Per Day", min_value=0.0, max_value=16.0, value=2.0, step=0.1)

with age_hours_col3:
    physical_hours = st.number_input("Physical Activity Hours Per Day", min_value=0.0, max_value=16.0, value=1.0, step=0.1)
    gpa = st.number_input("GPA (1.0 - 4.0)", min_value=1.0, max_value=4.0, value=3.0, step=0.01)

# Predict button
if st.button("Predict Stress Level"):
    # Create dataframe
    input_data = pd.DataFrame([[
        study_hours, screen_time, sleep_hours, social_hours, physical_hours, gpa
    ]], columns=feature_names)

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Make prediction
    pred_numeric = model.predict(input_scaled)[0]
    pred_label = le.inverse_transform([pred_numeric])[0]

    st.success(f"Predicted Stress Level: **{pred_label}**")