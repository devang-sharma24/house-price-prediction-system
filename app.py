"""
Simple Streamlit interface for the House Price Prediction System.

Run after training:
    streamlit run app.py
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("model/house_price_model.pkl")
FEATURES_PATH = Path("model/feature_names.pkl")

st.set_page_config(page_title="House Price Prediction System", page_icon="🏠")

st.title("🏠 House Price Prediction System")
st.write("Enter the house and location characteristics below to estimate the median house value.")

if not MODEL_PATH.exists():
    st.warning("Model not found. First run: python train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURES_PATH)

col1, col2 = st.columns(2)

with col1:
    med_inc = st.number_input("Median Income (MedInc)", min_value=0.0, value=3.5, step=0.1)
    house_age = st.number_input("House Age (HouseAge)", min_value=0.0, value=25.0, step=1.0)
    ave_rooms = st.number_input("Average Rooms (AveRooms)", min_value=1.0, value=5.0, step=0.1)
    ave_bedrms = st.number_input("Average Bedrooms (AveBedrms)", min_value=0.0, value=1.0, step=0.1)

with col2:
    population = st.number_input("Population", min_value=0.0, value=1000.0, step=50.0)
    ave_occup = st.number_input("Average Occupancy (AveOccup)", min_value=0.0, value=3.0, step=0.1)
    latitude = st.number_input("Latitude", value=35.0, step=0.1)
    longitude = st.number_input("Longitude", value=-120.0, step=0.1)

if st.button("Predict House Value"):
    row = pd.DataFrame([[
        med_inc, house_age, ave_rooms, ave_bedrms,
        population, ave_occup, latitude, longitude
    ]], columns=feature_names)

    prediction = float(model.predict(row)[0])
    dollars = prediction * 100000

    st.success(f"Estimated Median House Value: ${dollars:,.0f}")
    st.caption("The underlying dataset expresses the target in units of $100,000.")
