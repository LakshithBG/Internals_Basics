"""
Task 4 — Retraining Pipeline
Run: python3 src/retrain.py
Must run AFTER train.py
"""

import json
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH     = os.path.join(BASE_DIR, "data", "training_data.csv")
NEW_DATA_PATH  = os.path.join(BASE_DIR, "data", "new_data.csv")
MODELS_DIR     = os.path.join(BASE_DIR, "models")
RESULTS_DIR    = os.path.join(BASE_DIR, "results")

FEATURES          = ["severity_level", "alerts_count", "analyst_experience", "is_automated"]
TARGET            = "resolution_hours"
MIN_IMPROVEMENT   = 0.5


def calc_rmse(y_true, y_pred):
    return float(round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4))


def build_model(name):
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=100, random_state=42)
    return LinearRegression()


def run():
    # Load champion info
    info_path = os.path.join(MODELS_DIR, "best_model_info.json")
    if not os.path.exists(info_path):
        raise FileNotFoundError(
            "models/best_model_info.json not found. Run src/train.py first!"
        )
    with open(info_path) as f:
        info = json.load(f)

    champion_name = info["name"]
    champion_rmse = info["rmse"]

    # Load datasets
    df_train    = pd.read_csv(TRAIN_PATH)
    df_new      = pd.read_csv(NEW_DATA_PATH)
    df_combined = pd.concat([df_train, df_new], ignore_index=True)

    original_rows = len(df_train)
    new_rows      = len(df_new)
    combined_rows = len(df_combined)

    print(f"Rows — original: {original_rows}  new: {new_rows}  combined: {combined_rows}")

    # Same test split from original training data (fair comparison)
    _, X_test, _, y_test = train_test_split(
        df_train[FEATURES], df_train[TARGET],
        test_size=0.2, random_state=42
    )

    # Retrain on combined data
    retrained = build_model(champion_name)
    retrained.fit(df_combined[FEATURES], df_combined[TARGET])
    retrained_rmse = calc_rmse(y_test, retrained.predict(X_test))

    improvement = float(round(champion_rmse - retrained_rmse, 4))
    action      = "promoted" if improvement >= MIN_IMPROVEMENT else "kept_champion"

    print(f"Champion RMSE : {champion_rmse}")
    print(f"Retrained RMSE: {retrained_rmse}")
    print(f"Improvement   : {improvement}")
    print(f"Action        : {action}")

    if action == "promoted":
        joblib.dump(retrained, os.path.join(MODELS_DIR, "best_model.pkl"))
        print("✓ Retrained model promoted and saved.")
    else:
        print("✗ Champion retained (improvement below 0.5 threshold).")

    # Save result
    os.makedirs(RESULTS_DIR, exist_ok=True)
    result = {
        "original_data_rows":       original_rows,
        "new_data_rows":            new_rows,
        "combined_data_rows":       combined_rows,
        "champion_rmse":            champion_rmse,
        "retrained_rmse":           retrained_rmse,
        "improvement":              improvement,
        "min_improvement_threshold": MIN_IMPROVEMENT,
        "action":                   action,
        "comparison_metric":        "rmse",
    }
    out = os.path.join(RESULTS_DIR, "step4_s8.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved → {out}")


if __name__ == "__main__":
    run()
