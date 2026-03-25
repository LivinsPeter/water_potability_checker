import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ----------------------------
# Load Model & Scaler
# ----------------------------

model = joblib.load("water_quality_model.pkl")
scaler = joblib.load("scaler.pkl")

# ----------------------------
# Feature Names (MUST match training order exactly)
# ----------------------------

feature_names = joblib.load("feature_names.pkl")

# ----------------------------
# Feature Importance (Global)
# ----------------------------

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

# ----------------------------
# UI
# ----------------------------

st.title("TRISENSE - Water Potability Checker")

ph = st.number_input("pH")
hardness = st.number_input("Hardness")
solids = st.number_input("Solids")
chloramines = st.number_input("Chloramines")
sulfate = st.number_input("Sulfate")
conductivity = st.number_input("Conductivity")
organic_carbon = st.number_input("Organic Carbon")
trihalo = st.number_input("Trihalomethanes")
turbidity = st.number_input("Turbidity")

# ----------------------------
# Prediction Logic
# ----------------------------

if st.button("Check Water Quality"):

    input_data = np.array([[ph, hardness, solids, chloramines,
                            sulfate, conductivity, organic_carbon,
                            trihalo, turbidity]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)

    confidence = max(probability[0]) * 100

    if prediction[0] == 1:
        st.success("Water is Potable (Safe to Drink)")
    else:
        st.error("Water is Not Potable (Unsafe to Drink)")

    st.write(f"Model Confidence: {confidence:.2f}%")

    # ----------------------------
    # Show Top Contributing Factors
    # ----------------------------

    st.subheader("Top Contributing Parameters (Global Importance)")

    top_features = feature_importance.head(3)

    for index, row in top_features.iterrows():
        st.write(f"{row['Feature']} (Importance Score: {row['Importance']:.3f})")

    st.subheader("Feature Importance Chart")
    st.bar_chart(feature_importance.set_index("Feature"))