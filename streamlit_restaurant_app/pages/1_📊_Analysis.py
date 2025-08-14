import streamlit as st
import os

st.title("📊 Analysis Page")
st.write("Below are the key findings and visualizations from the EDA.")

# Path to data folder
data_path = "data"

# List all PNG files in data folder
images = [f for f in os.listdir(data_path) if f.lower().endswith(".png")]

# Show each image with caption
for img in sorted(images):
    st.image(os.path.join(data_path, img), caption=img, use_column_width=True)

st.info("These plots are based on the dataset's exploratory data analysis (EDA).")
