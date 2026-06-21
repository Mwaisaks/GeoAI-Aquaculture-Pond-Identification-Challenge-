"""
GeoAI Aquaculture Pond Identification — Modeling, Calibration & Submission
===========================================================================
Reads the engineered features from 02_feature_engineering.py and:
  1. Baselines: LogReg, RF, LightGBM under LOGO CV (our trusted scheme)
  2. Calibrates the best model (Platt/isotonic) — critical at fixed 0.5 threshold
  3. Adversarial-fold comparison (holds out most "test-like" train points)
  4. Final ensemble + submission.csv
"""

# %% [markdown]
# ## 0. Setup

# %%
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.cluster import KMeans
import lightgbm as lgb

SEED = 42
DATA_DIR = "data"

# %% [markdown]
# ## 1. Load engineered features (from 02_feature_engineering.py)

# %%
X_train = pd.read_csv("X_train.csv")
X_test  = pd.read_csv("X_test.csv")
train_raw = pd.read_csv(f"{DATA_DIR}/Train.csv")
test_raw  = pd.read_csv(f"{DATA_DIR}/Test.csv")

TARGET = "label"
y_train = train_raw[TARGET]

# Region groups for LOGO CV (same KMeans(k=2) as feature engineering)
GEO_COLS = ["lat", "lon"]
all_coords = pd.concat([train_raw[GEO_COLS], test_raw[GEO_COLS]], ignore_index=True)
km2 = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(all_coords)
groups = pd.Series(km2.predict(train_raw[GEO_COLS]), index=train_raw.index)

print(f"X_train: {X_train.shape}  X_test: {X_test.shape}")
print(f"Label balance: {y_train.value_counts().to_dict()}")
print(f"Groups: {groups.value_counts().to_dict()}")

# %% [markdown]
# ## 2. Shared utilities

# %%
def competition_score(y_true, y_pred_binary, y_pred_proba):
    f1  = f1_score(y_true, y_pred_binary, zero_division=0)
    auc = roc_auc_score(y_true, y_pred_proba)
    return 0.6 * f1 + 0.4 * auc

logo = LeaveOneGroupOut()

def logo_cv(model, X, y, grp, model_name, calibrate=False, cal_method="sigmoid"):
    fold_scores, f1s, aucs = [], [], []
    for fold, (tr_idx, val_idx) in enumerate(logo.split(X, y, grp)):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        if calibrate:
            m = CalibratedClassifierCV(model, method=cal_method, cv=3)
        else:
            m = model
        m.fit(X_tr, y_tr)

        y_pred = m.predict(X_val)
        y_prob = m.predict_proba(X_val)[:, 1]

        score = competition_score(y_val, y_pred, y_prob)
        f1    = f1_score(y_val, y_pred, zero_division=0)
        auc   = roc_auc_score(y_val, y_prob)
        fold_scores.append(score)
        f1s.append(f1)
        aucs.append(auc)
        print(f"  {model_name} fold {fold}: comp={score:.4f}  F1={f1:.4f}  AUC={auc:.4f}  "
              f"val_n={len(val_idx)}  val_pos={y_val.sum()}")

    mean_score = np.mean(fold_scores)
    print(f"  => {model_name}: comp={mean_score:.4f}  F1={np.mean(f1s):.4f}  AUC={np.mean(aucs):.4f}\n")
    return mean_score, np.mean(f1s), np.mean(aucs)

# %% [markdown]
# ## 3. Baseline models under LOGO CV

# %%
print("=== LOGISTIC REGRESSION ===")
lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED)
lr_score, lr_f1, lr_auc = logo_cv(lr, X_train, y_train, groups, "LogReg")

print("=== RANDOM FOREST ===")
rf = RandomForestClassifier(n_estimators=500, max_depth=8, class_weight="balanced",
                             min_samples_leaf=3, random_state=SEED, n_jobs=-1)
rf_score, rf_f1, rf_auc = logo_cv(rf, X_train, y_train, groups, "RF")

print("=== LIGHTGBM ===")
lgbm = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=6,
    min_child_samples=10,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    random_state=SEED,
    n_jobs=-1,
    verbose=-1,
)
lgbm_score, lgbm_f1, lgbm_auc = logo_cv(lgbm, X_train, y_train, groups, "LightGBM")

# %% [markdown]
# ## 4. Calibration effect on the best base model

# %%
print("=== LIGHTGBM + Platt calibration ===")
lgbm_cal = lgb.LGBMClassifier(
    n_estimators=500, learning_rate=0.05, num_leaves=31, max_depth=6,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    random_state=SEED, n_jobs=-1, verbose=-1,
)
lgbm_cal_score, lgbm_cal_f1, lgbm_cal_auc = logo_cv(
    lgbm_cal, X_train, y_train, groups, "LightGBM+Platt", calibrate=True, cal_method="sigmoid"
)

print("=== LIGHTGBM + Isotonic calibration ===")
lgbm_iso = lgb.LGBMClassifier(
    n_estimators=500, learning_rate=0.05, num_leaves=31, max_depth=6,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    random_state=SEED, n_jobs=-1, verbose=-1,
)
lgbm_iso_score, lgbm_iso_f1, lgbm_iso_auc = logo_cv(
    lgbm_iso, X_train, y_train, groups, "LightGBM+Isotonic", calibrate=True, cal_method="isotonic"
)

# %% [markdown]
# ## 5. Adversarial fold — holds out the train subset most similar to test
# This mimics the temporal gap more directly than geographic LOO.

# %%
from sklearn.ensemble import RandomForestClassifier as RFC

non_feat = {"ID", "lon", "lat", "label"}
feat_cols_raw = [c for c in train_raw.columns if c not in non_feat]

adv_X = pd.concat([train_raw[feat_cols_raw], test_raw[feat_cols_raw]], ignore_index=True)
adv_y = np.array([0] * len(train_raw) + [1] * len(test_raw))

adv_clf = RFC(n_estimators=300, max_depth=5, random_state=SEED, n_jobs=-1)
adv_clf.fit(adv_X.fillna(-999), adv_y)

# P(is_test) for each training row
train_adv_proba = adv_clf.predict_proba(train_raw[feat_cols_raw].fillna(-999))[:, 1]
print(f"Adversarial train scores: min={train_adv_proba.min():.3f}  "
      f"max={train_adv_proba.max():.3f}  mean={train_adv_proba.mean():.3f}")

# Hold out the top-30% most test-like as validation
threshold_adv = np.percentile(train_adv_proba, 70)
adv_val_mask = train_adv_proba >= threshold_adv
adv_tr_mask  = ~adv_val_mask

print(f"Adversarial val fold: {adv_val_mask.sum()} samples  "
      f"(pos={y_train[adv_val_mask].sum()})")

best_lgbm = lgb.LGBMClassifier(
    n_estimators=500, learning_rate=0.05, num_leaves=31, max_depth=6,
    min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    random_state=SEED, n_jobs=-1, verbose=-1,
)
best_lgbm.fit(X_train[adv_tr_mask], y_train[adv_tr_mask])
y_pred_adv = best_lgbm.predict(X_train[adv_val_mask])
y_prob_adv = best_lgbm.predict_proba(X_train[adv_val_mask])[:, 1]
adv_fold_score = competition_score(y_train[adv_val_mask], y_pred_adv, y_prob_adv)
print(f"Adversarial fold: comp={adv_fold_score:.4f}  "
      f"F1={f1_score(y_train[adv_val_mask], y_pred_adv, zero_division=0):.4f}  "
      f"AUC={roc_auc_score(y_train[adv_val_mask], y_prob_adv):.4f}")

# %% [markdown]
# ## 6. Summary table

# %%
print("\n========== MODEL COMPARISON SUMMARY ==========")
results = [
    ("LogReg",                  lr_score,       lr_f1,       lr_auc),
    ("RandomForest",            rf_score,       rf_f1,       rf_auc),
    ("LightGBM",                lgbm_score,     lgbm_f1,     lgbm_auc),
    ("LightGBM+Platt",          lgbm_cal_score, lgbm_cal_f1, lgbm_cal_auc),
    ("LightGBM+Isotonic",       lgbm_iso_score, lgbm_iso_f1, lgbm_iso_auc),
    ("LightGBM (adv fold)",     adv_fold_score, 0,           0),
]
for name, comp, f1, auc in results:
    print(f"  {name:<25} comp={comp:.4f}  F1={f1:.4f}  AUC={auc:.4f}")

# %% [markdown]
# ## 7. Final model — tuned LightGBM (from 04_tune.py Optuna search), train on all data

# %%
import json, os
if os.path.exists("best_params.json"):
    with open("best_params.json") as f:
        tuned = json.load(f)
    print(f"Using tuned params (LOGO CV score: {tuned['best_score']:.4f})")
    tuned_params = tuned["params"]
else:
    print("best_params.json not found — using default params")
    tuned_params = {
        "n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "max_depth": 6,
        "min_child_samples": 10, "subsample": 0.8, "colsample_bytree": 0.8,
        "scale_pos_weight": (y_train == 0).sum() / (y_train == 1).sum(),
    }

final_model = lgb.LGBMClassifier(
    **tuned_params,
    random_state=SEED, n_jobs=-1, verbose=-1,
)
final_model.fit(X_train, y_train)

y_prob_test = final_model.predict_proba(X_test)[:, 1]
y_pred_test = (y_prob_test >= 0.5).astype(int)

sample_sub = pd.read_csv(f"{DATA_DIR}/SampleSubmission.csv")
submission = pd.DataFrame({
    "ID":        test_raw["ID"].values,
    "TargetF1":  y_pred_test,
    "TargetRAUC": y_prob_test,
})
assert list(submission["ID"]) == list(sample_sub["ID"]), "ID order mismatch!"
submission.to_csv("submission.csv", index=False)
print(f"\nSubmission saved: {submission.shape}")
print(submission.head(10))
print(f"\nPredicted pond rate: {y_pred_test.mean():.3f}")
print(f"Prob stats: min={y_prob_test.min():.3f}  max={y_prob_test.max():.3f}  mean={y_prob_test.mean():.3f}")
