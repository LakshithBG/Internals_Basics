"""
Task 3 — Model Versioning
Run: python3 src/register_model.py
Must run AFTER train.py
"""

import json
import os
import warnings
warnings.filterwarnings("ignore")

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MLRUNS_DIR  = os.path.join(BASE_DIR, "mlruns")

REGISTERED_MODEL_NAME = "shieldops-resolution-hours-predictor"


def run():
    # Load best model info saved by train.py
    info_path = os.path.join(MODELS_DIR, "best_model_info.json")
    if not os.path.exists(info_path):
        raise FileNotFoundError(
            "models/best_model_info.json not found. Run src/train.py first!"
        )
    with open(info_path) as f:
        info = json.load(f)

    run_id  = info["run_id"]
    mae_val = info["mae"]

    # Connect to local MLflow
    tracking_uri = "file://" + MLRUNS_DIR
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    # Get artifact URI for that run
    run_data     = client.get_run(run_id)
    artifact_uri = run_data.info.artifact_uri
    model_uri    = artifact_uri + "/model"

    print(f"Registering model from run: {run_id}")
    print(f"Model URI: {model_uri}")

    # Register model
    mv      = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
    version = int(mv.version)
    print(f"Registered: {REGISTERED_MODEL_NAME}  version={version}")

    # Save result
    os.makedirs(RESULTS_DIR, exist_ok=True)
    result = {
        "registered_model_name": REGISTERED_MODEL_NAME,
        "version":               version,
        "run_id":                run_id,
        "source_metric":         "mae",
        "source_metric_value":   mae_val,
    }
    out = os.path.join(RESULTS_DIR, "step3_s6.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved → {out}")


if __name__ == "__main__":
    run()
