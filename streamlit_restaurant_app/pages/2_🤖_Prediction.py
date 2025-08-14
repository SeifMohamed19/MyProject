import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
from tensorflow.keras.models import load_model

# ===== Load Models and Artifacts =====
with open("artifacts/columns.json", "r") as f:
    columns = json.load(f)

with open("artifacts/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

with open("artifacts/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

nn_model = load_model("models/nn_model.h5")

with open("models/best_model.pkl", "rb") as f:
    best_model = pickle.load(f)

# ===== Streamlit Page =====
st.title("Customer Churn Prediction")

st.write("Fill in the details below to predict if the customer will churn:")

# Dynamically create inputs for each column (except target)
user_data = {}
for col in columns:
    if col != "Churn":  # Avoid target variable
        user_data[col] = st.text_input(f"Enter {col}")

# Prediction button
if st.button("Predict"):
    try:
        # Convert inputs to DataFrame
        input_df = pd.DataFrame([user_data])

        # Encode categorical values using label encoder if available
        for col in input_df.columns:
            if col in label_encoder and col in input_df:
                input_df[col] = label_encoder[col].transform(input_df[col])

        # Scale numeric features
        input_scaled = scaler.transform(input_df)

        # Predict using the best model (sklearn)
        best_pred = best_model.predict(input_scaled)
        best_pred_label = "Churn" if best_pred[0] == 1 else "No Churn"

        # Predict using neural network
        nn_pred = nn_model.predict(input_scaled)
        nn_pred_label = "Churn" if nn_pred[0][0] >= 0.5 else "No Churn"

        # Display results
        st.success(f"Best Model Prediction: {best_pred_label}")
        st.info(f"Neural Network Prediction: {nn_pred_label}")

    except Exception as e:
        st.error(f"Error: {e}")
