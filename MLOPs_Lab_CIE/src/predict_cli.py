"""
Task 2 — Docker Packaging / CLI Predictor
Run locally:
    python3 src/predict_cli.py --severity_level 3 --alerts_count 35 \
        --analyst_experience 5 --is_automated 1 --save_result

Run in Docker:
    docker run shieldops-predictor:v1 \
        --severity_level 3 --alerts_count 35 \
        --analyst_experience 5 --is_automated 1
"""

import argparse
import json
import os
import numpy as np
import joblib

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE_DIR, "models", "best_model.pkl")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def parse_args():
    p = argparse.ArgumentParser(description="ShieldOps Incident Resolution Predictor")
    p.add_argument("--severity_level",     type=float, required=True)
    p.add_argument("--alerts_count",       type=float, required=True)
    p.add_argument("--analyst_experience", type=float, required=True)
    p.add_argument("--is_automated",       type=float, required=True)
    p.add_argument("--save_result", action="store_true",
                   help="Save results/step2_s3.json")
    return p.parse_args()


def main():
    args  = parse_args()
    model = joblib.load(MODEL_PATH)

    X    = np.array([[args.severity_level, args.alerts_count,
                      args.analyst_experience, args.is_automated]])
    pred = float(round(float(model.predict(X)[0]), 4))
    print(f"Predicted resolution_hours: {pred}")

    if args.save_result:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        result = {
            "image_name": "shieldops-predictor",
            "image_tag":  "v1",
            "base_image": "python:3.12-slim",
            "test_input": {
                "severity_level":     int(args.severity_level),
                "alerts_count":       int(args.alerts_count),
                "analyst_experience": int(args.analyst_experience),
                "is_automated":       int(args.is_automated),
            },
            "prediction": pred,
        }
        out = os.path.join(RESULTS_DIR, "step2_s3.json")
        with open(out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved → {out}")


if __name__ == "__main__":
    main()
