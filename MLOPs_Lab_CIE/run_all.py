"""
run_all.py — Run all 4 MLOps CIE tasks in sequence.
Execute from inside the MLOPs_Lab_CIE/ folder:
    python run_all.py
"""

import subprocess
import sys
import os

def run(script):
    print(f"\n{'='*60}")
    print(f"  Running: {script}")
    print(f"{'='*60}")
    result = subprocess.run([sys.executable, script], check=True)
    return result

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    run("src/train.py")           # Task 1 — generates step1_s1.json
    run("src/register_model.py")  # Task 3 — generates step3_s6.json
    run("src/retrain.py")         # Task 4 — generates step4_s8.json

    # Task 2 — generate step2_s3.json via predict_cli (no Docker needed for JSON)
    print(f"\n{'='*60}")
    print("  Running: src/predict_cli.py (Task 2 result)")
    print(f"{'='*60}")
    subprocess.run([
        sys.executable, "src/predict_cli.py",
        "--severity_level", "3",
        "--alerts_count", "35",
        "--analyst_experience", "5",
        "--is_automated", "1",
        "--save_result"
    ], check=True)

    print("\n✅  All tasks complete! Check results/ folder:")
    for f in ["step1_s1.json", "step2_s3.json", "step3_s6.json", "step4_s8.json"]:
        path = os.path.join("results", f)
        exists = "✓" if os.path.exists(path) else "✗ MISSING"
        print(f"   {exists}  {path}")
