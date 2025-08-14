import streamlit as st

# Page configuration
st.set_page_config(page_title="Restaurant Project", page_icon="🍽️", layout="wide")

# Title and intro text
st.title("🍽️ Restaurant Data Project")
st.write("""
Welcome to the Restaurant Data Analysis & Prediction App.

**Pages:**
- **Analysis:** View EDA visualizations and insights.
- **Prediction:** Enter restaurant details to get predictions from:
    - Best ML Model
    - Neural Network Model
""")

