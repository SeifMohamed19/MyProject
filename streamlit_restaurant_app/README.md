
# 🍽️ Restaurant Analytics & Prediction (Streamlit App)

This is a **2-page Streamlit app**:
- **📊 Analysis**: EDA visualizations and quick insights.
- **🤖 Prediction**: Train two models (best traditional ML + neural network) and make predictions for a new restaurant.

The app is **dataset-agnostic**: upload your CSV, pick a target column, and go.

---

## 🚀 Run locally

1. Create and activate a virtual environment (recommended).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run Home.py
   ```
4. In the UI:
   - Go to **Home** → upload your CSV → pick **target** → (optionally) create a **sample**.
   - Switch to **📊 Analysis** and **🤖 Prediction** from the sidebar.

---

## ☁️ Deploy on Streamlit Cloud

1. Push these files to a **public GitHub repository** (e.g., `streamlit_restaurant_app`).
2. Go to **Streamlit Cloud** → **New app** → connect your GitHub → select the repo and `Home.py` as the entrypoint.
3. Keep **Python version** at default and add no secrets (unless your dataset is private).
4. For large datasets, either:
   - Use the **sample** you generated (`sample.csv`) and upload it from the Home page at runtime, or
   - Commit a small `data/sample.csv` to the repository and modify the app to load it automatically.

**Tip:** Streamlit Cloud has limited resources. Training on a **1–2% sample** is recommended for quick demos.

---

## 📁 Project structure

```text
Home.py                 # Entry page (upload data, sampling)
pages/
  1_📊_Analysis.py      # EDA page
  2_🤖_Prediction.py    # Train & Predict page
models.py               # Training & prediction utilities
utils.py                # Preprocessing and helpers
artifacts/              # Saved pipelines (auto-created)
data/                   # Put optional CSVs here (not required)
requirements.txt        # Python deps
.streamlit/config.toml  # Theme (optional)
```

---

## 🧠 About the "Neural Network"

To keep deployment light and fast, the app uses **scikit-learn's MLP** (multi-layer perceptron) as the neural network model. This avoids heavy TensorFlow/PyTorch installs while still meeting the "Neural Network" requirement.

If you *must* use Keras/TensorFlow, add `tensorflow` to `requirements.txt` and replace the MLP with a Keras model + `tf.keras.wrappers.scikit_learn.KerasClassifier`. Keep in mind deployment may be slower.

---

## 🧪 Reproducibility

- Models are saved under `artifacts/` after training, and reloaded on the next run.
- The app infers problem type: **classification** for categorical/low-unique targets, **regression** for numeric targets with many unique values.

---

## 🔧 Common tweaks

- Edit model choices/parameters in `models.py`.
- Modify preprocessing (scaling/encoding) in `utils.py`.
- Customize plots on the **Analysis** page.
```
