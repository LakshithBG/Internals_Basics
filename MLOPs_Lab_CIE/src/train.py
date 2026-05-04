"""
Task 1 — Experiment Tracking & Model Comparison
Run: python3 src/train.py
"""

import json
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(BASE_DIR, "data", "training_data.csv")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MLRUNS_DIR  = os.path.join(BASE_DIR, "mlruns")

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

EXPERIMENT_NAME = "shieldops-resolution-hours"
FEATURES = ["severity_level", "alerts_count", "analyst_experience", "is_automated"]
TARGET   = "resolution_hours"


def compute_metrics(y_true, y_pred):
    mae  = float(round(mean_absolute_error(y_true, y_pred), 4))
    rmse = float(round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4))
    return mae, rmse


def run():
    # Load data
    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURES]
    y  = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # MLflow setup
    mlflow.set_tracking_uri("file://" + MLRUNS_DIR)
    mlflow.set_experiment(EXPERIMENT_NAME)

    models_cfg = [
        {
            "name":   "LinearRegression",
            "model":  LinearRegression(),
            "params": {"fit_intercept": True},
        },
        {
            "name":   "RandomForest",
            "model":  RandomForestRegressor(n_estimators=100, random_state=42),
            "params": {"n_estimators": 100, "random_state": 42},
        },
    ]

    results_models = []

    for cfg in models_cfg:
        with mlflow.start_run(run_name=cfg["name"]) as run:
            mlflow.set_tag("priority", "high")
            mlflow.log_params(cfg["params"])

            cfg["model"].fit(X_train, y_train)
            preds      = cfg["model"].predict(X_test)
            mae, rmse  = compute_metrics(y_test, preds)

            mlflow.log_metric("mae",  mae)
            mlflow.log_metric("rmse", rmse)
            mlflow.sklearn.log_model(cfg["model"], artifact_path="model")

            cfg["run_id"] = run.info.run_id
            cfg["mae"]    = mae
            cfg["rmse"]   = rmse

        print(f"[{cfg['name']}]  MAE={mae}  RMSE={rmse}  run_id={cfg['run_id']}")
        results_models.append({"name": cfg["name"], "mae": mae, "rmse": rmse})

    # Best model by MAE
    best = min(models_cfg, key=lambda c: c["mae"])
    print(f"\nBest model → {best['name']}  (MAE={best['mae']})")

    # Save best model to disk
    joblib.dump(best["model"], os.path.join(MODELS_DIR, "best_model.pkl"))
    with open(os.path.join(MODELS_DIR, "best_model_info.json"), "w") as f:
        json.dump({
            "name":   best["name"],
            "run_id": best["run_id"],
            "mae":    best["mae"],
            "rmse":   best["rmse"],
        }, f, indent=2)

    # Save step1 result
    result = {
        "experiment_name":   EXPERIMENT_NAME,
        "models":            results_models,
        "best_model":        best["name"],
        "best_metric_name":  "mae",
        "best_metric_value": best["mae"],
    }
    out = os.path.join(RESULTS_DIR, "step1_s1.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved → {out}")


if __name__ == "__main__":
    run()
