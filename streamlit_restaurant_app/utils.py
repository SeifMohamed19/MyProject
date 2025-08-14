
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def set_state_if_absent(key, value):
    if key not in st.session_state:
        st.session_state[key] = value

def sample_df_stratified(df: pd.DataFrame, target_col: str, frac: float = 0.02, random_state: int = 42):
    """Create a small stratified (if possible) sample for deployment demos."""
    frac = max(0.001, min(1.0, float(frac)))
    if target_col in df.columns:
        n_unique = df[target_col].nunique()
        if not pd.api.types.is_numeric_dtype(df[target_col]) and n_unique > 1 and n_unique < 50:
            # Stratify for classification-like targets
            return (df.groupby(target_col, group_keys=False)
                      .apply(lambda x: x.sample(max(1, int(len(x)*frac)), random_state=random_state))
                      .reset_index(drop=True))
    # Fallback simple sample
    return df.sample(frac=frac, random_state=random_state).reset_index(drop=True)

def build_preprocessor(df: pd.DataFrame, target: str):
    X = df.drop(columns=[target])
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop"
    )
    return preprocessor, numeric_features, categorical_features

def build_input_form_defaults(df: pd.DataFrame, target: str):
    """Return a dict mapping column -> metadata for building Streamlit input widgets."""
    X = df.drop(columns=[target])
    meta = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            meta[col] = {"type": "numeric", "median": float(X[col].median()) if X[col].notna().any() else 0.0}
        else:
            # choices from top 50 frequent values
            choices = (
                X[col].astype(str).fillna("Unknown").value_counts().index.tolist()
            )[:50]
            if "Unknown" not in choices:
                choices = ["Unknown"] + choices
            meta[col] = {"type": "categorical", "choices": choices}
    return meta
