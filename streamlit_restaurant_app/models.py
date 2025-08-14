
import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, r2_score, mean_absolute_error
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from utils import build_preprocessor

ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

def _score_model(model, X_test, y_test, problem_type: str) -> Dict[str, float]:
    if problem_type == "classification":
        # Try to compute proba for AUC; fallback to decision function if available
        metrics = {}
        y_pred = model.predict(X_test)
        metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
        metrics["f1"] = float(f1_score(y_test, y_pred, average="weighted"))
        try:
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)
                if y_prob.shape[1] == 2:
                    auc = roc_auc_score(y_test, y_prob[:,1])
                    metrics["roc_auc"] = float(auc)
                else:
                    # One-vs-rest macro AUC
                    auc = roc_auc_score(pd.get_dummies(y_test).values, y_prob, multi_class="ovr")
                    metrics["roc_auc_macro"] = float(auc)
            elif hasattr(model, "decision_function"):
                scores = model.decision_function(X_test)
                if scores.ndim == 1:
                    auc = roc_auc_score(y_test, scores)
                    metrics["roc_auc"] = float(auc)
            # else skip AUC
        except Exception:
            pass
        return metrics
    else:
        y_pred = model.predict(X_test)
        return {
            "r2": float(r2_score(y_test, y_pred)),
            "mae": float(mean_absolute_error(y_test, y_pred))
        }

def train_models(df: pd.DataFrame, target: str, problem_type: str, test_size: float=0.2, random_state: int=42) -> Dict[str, Any]:
    preprocessor, num_cols, cat_cols = build_preprocessor(df, target)
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if problem_type=="classification" else None
    )

    if problem_type == "classification":
        candidates = {
            "LogReg": LogisticRegression(max_iter=1000, n_jobs=None),
            "RF": RandomForestClassifier(n_estimators=300, random_state=random_state)
        }
        nn_model = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=300, random_state=random_state)
        scoring = "f1_weighted"
    else:
        candidates = {
            "LinReg": LinearRegression(),
            "RFReg": RandomForestRegressor(n_estimators=300, random_state=random_state)
        }
        nn_model = MLPRegressor(hidden_layer_sizes=(64,32), max_iter=300, random_state=random_state)
        scoring = "r2"

    # Build pipelines
    pipes = {name: Pipeline(steps=[("preprocess", preprocessor), ("model", m)]) for name, m in candidates.items()}
    nn_pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", nn_model)])

    # Cross-validate candidates
    cv_scores = {}
    for name, pipe in pipes.items():
        try:
            scores = cross_val_score(pipe, X_train, y_train, cv=3, scoring=scoring, n_jobs=None)
            cv_scores[name] = float(np.mean(scores))
        except Exception as e:
            cv_scores[name] = float("nan")

    # Pick best by CV
    best_name = max(cv_scores, key=lambda k: (cv_scores[k] if not np.isnan(cv_scores[k]) else -1e9))
    best_pipe = pipes[best_name]

    # Fit both best and nn
    best_pipe.fit(X_train, y_train)
    nn_pipe.fit(X_train, y_train)

    # Evaluate
    metrics = {
        "best_model": {
            "name": best_name,
            **_score_model(best_pipe, X_test, y_test, problem_type)
        },
        "nn_model": _score_model(nn_pipe, X_test, y_test, problem_type)
    }

    # Save artifacts
    joblib.dump(preprocessor, os.path.join(ARTIFACTS_DIR, "preprocessor.pkl"))
    joblib.dump(best_pipe, os.path.join(ARTIFACTS_DIR, "best_model.pkl"))
    joblib.dump(nn_pipe, os.path.join(ARTIFACTS_DIR, "nn_model.pkl"))

    return {"metrics": metrics, "best_name": best_name}

def load_or_train_models(df: pd.DataFrame, target: str, problem_type: str, test_size: float=0.2, random_state: int=42):
    preproc_path = os.path.join(ARTIFACTS_DIR, "preprocessor.pkl")
    best_path = os.path.join(ARTIFACTS_DIR, "best_model.pkl")
    nn_path = os.path.join(ARTIFACTS_DIR, "nn_model.pkl")
    if os.path.exists(preproc_path) and os.path.exists(best_path) and os.path.exists(nn_path):
        # Load metrics? Not stored; return a stub
        return {"metrics": {"info": "Loaded existing models from artifacts"}} 
    return train_models(df, target, problem_type, test_size, random_state)

def predict_with_models(raw_inputs: dict) -> Dict[str, Any]:
    best_path = os.path.join(ARTIFACTS_DIR, "best_model.pkl")
    nn_path = os.path.join(ARTIFACTS_DIR, "nn_model.pkl")
    if not (os.path.exists(best_path) and os.path.exists(nn_path)):
        raise RuntimeError("Models not found. Train first.")
    best_model = joblib.load(best_path)
    nn_model = joblib.load(nn_path)

    # Build single-row DataFrame consistent with training columns
    X_df = pd.DataFrame([raw_inputs])
    best_pred = best_model.predict(X_df)[0]
    nn_pred = nn_model.predict(X_df)[0]
    # If classification and labels are numeric/strings, we just return them
    return {"best": str(best_pred), "nn": str(nn_pred)}
