"""
GeoAI Aquaculture Pond Identification — Hyperparameter Tuning
==============================================================
Optuna search over LightGBM hyperparameters using LOGO CV as the objective.
Run after 02_feature_engineering.py (needs X_train.csv).

Usage: python 04_tune.py
Best params are printed and saved to best_params.json.
"""

# %%
import pandas as pd
import numpy as np
import json
import warnings
warnings.filterwarnings("ignore")

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import lightgbm as lgb
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.cluster import KMeans

SEED = 42
DATA_DIR = "data"
N_TRIALS = 80

# %%
X_train = pd.read_csv("X_train.csv")
train_raw = pd.read_csv(f"{DATA_DIR}/Train.csv")
test_raw  = pd.read_csv(f"{DATA_DIR}/Test.csv")

y_train = train_raw["label"]

GEO_COLS = ["lat", "lon"]
all_coords = pd.concat([train_raw[GEO_COLS], test_raw[GEO_COLS]], ignore_index=True)
km2 = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(all_coords)
groups = pd.Series(km2.predict(train_raw[GEO_COLS]), index=train_raw.index)

spw = (y_train == 0).sum() / (y_train == 1).sum()  # scale_pos_weight
logo = LeaveOneGroupOut()

def competition_score(y_true, y_pred_binary, y_pred_proba):
    f1  = f1_score(y_true, y_pred_binary, zero_division=0)
    auc = roc_auc_score(y_true, y_pred_proba)
    return 0.6 * f1 + 0.4 * auc

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", spw * 0.5, spw * 2.0),
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }

    fold_scores = []
    for tr_idx, val_idx in logo.split(X_train, y_train, groups):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr, y_tr)

        y_pred = model.predict(X_val)
        y_prob = model.predict_proba(X_val)[:, 1]
        fold_scores.append(competition_score(y_val, y_pred, y_prob))

    return np.mean(fold_scores)

# %%
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

print(f"\nBest LOGO score: {study.best_value:.4f}")
print("Best params:")
for k, v in study.best_params.items():
    print(f"  {k}: {v}")

with open("best_params.json", "w") as f:
    json.dump({"best_score": study.best_value, "params": study.best_params}, f, indent=2)
print("\nSaved to best_params.json")

# Optuna visualization (top trials)
print("\nTop 5 trials:")
trials_df = study.trials_dataframe()
print(trials_df.nlargest(5, "value")[["number", "value"] +
      [c for c in trials_df.columns if c.startswith("params_")]].to_string())
