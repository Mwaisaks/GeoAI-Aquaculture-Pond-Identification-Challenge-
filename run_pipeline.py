"""
GeoAI Aquaculture Pond Identification — End-to-End Pipeline
============================================================
Single entry point: raw CSVs -> submission.csv

Usage:
    python run_pipeline.py

Requires data/Train.csv, data/Test.csv, data/SampleSubmission.csv.
All intermediate outputs are regenerated from scratch.
Fully seeded and deterministic.
"""

import subprocess, sys, os, json

SEED = 42
PYTHON = sys.executable

def run(script, desc):
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"{'='*60}")
    result = subprocess.run([PYTHON, script], check=True)
    return result

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Step 1: Feature engineering
run("02_feature_engineering.py", "Step 1/3 — Feature engineering (393 features)")

# Step 2: Hyperparameter tuning (skip if best_params.json already exists)
if not os.path.exists("best_params.json"):
    run("04_tune.py", "Step 2/3 — Optuna hyperparameter tuning (80 trials)")
else:
    with open("best_params.json") as f:
        d = json.load(f)
    print(f"\nStep 2/3 — Skipping tuning (best_params.json exists, score={d['best_score']:.4f})")

# Step 3: Model training + submission
run("03_model.py", "Step 3/3 — Model training + submission generation")

print("\n" + "="*60)
print("  Pipeline complete — submission.csv ready")
print("="*60)
