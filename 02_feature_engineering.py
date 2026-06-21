"""
GeoAI Aquaculture Pond Identification — Feature Engineering
=============================================================
Generates shift-robust features from the raw 144-column time series.

Design rationale (see PLAN.md Phase 2 for full discussion):
- Raw band values in months 08-10 are simultaneously the most predictive AND
  most shifted (adversarial AUC 0.683, shift concentrated in late summer/fall).
  Direct use of those raw values will overfit to the training time period.
- Ratios/indices cancel the absolute-level drift that drives domain shift.
- Temporal statistics (mean, std, min, max across months) summarize the full
  annual cycle and are more stable across years than any single month.
- Per-location z-scoring removes the absolute amplitude entirely, leaving only
  the shape of the annual curve — which should be invariant to time period.
"""

# %% [markdown]
# ## 0. Setup

# %%
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.metrics import f1_score, roc_auc_score
import warnings
warnings.filterwarnings("ignore")

SEED = 42
DATA_DIR = "data"

# %% [markdown]
# ## 1. Load raw data

# %%
train_raw = pd.read_csv(f"{DATA_DIR}/Train.csv")
test_raw  = pd.read_csv(f"{DATA_DIR}/Test.csv")

TARGET     = "label"
ID_COL     = "ID"
GEO_COLS   = ["lat", "lon"]
BANDS      = ["VH", "VV", "blue", "green", "nir", "nira", "re1", "re2", "re3",
               "red", "swir1", "swir2"]
MONTHS     = [f"{m:02d}" for m in range(1, 13)]

print(f"Train: {train_raw.shape}  Test: {test_raw.shape}")

# %% [markdown]
# ## 2. Region assignment (lat/lon clustering → binary feature)
# KMeans(k=2) on the combined lat/lon pool so train and test get consistent labels.

# %%
all_coords = pd.concat([
    train_raw[GEO_COLS],
    test_raw[GEO_COLS]
], ignore_index=True)

km_region = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(all_coords)
train_raw["region"] = km_region.predict(train_raw[GEO_COLS])
test_raw["region"]  = km_region.predict(test_raw[GEO_COLS])

print("Train region distribution:")
if TARGET in train_raw.columns:
    print(train_raw.groupby("region")[TARGET].value_counts())
print("\nTest region distribution:", test_raw["region"].value_counts().to_dict())

# %% [markdown]
# ## 3. Feature engineering helpers

# %%
EPS = 1e-6  # avoid division by zero in ratio features

def safe_ratio(a, b):
    return a / (b + EPS)

def ndvi(nir, red):
    return (nir - red) / (nir + red + EPS)

def ndwi(green, nir):
    return (green - nir) / (green + nir + EPS)

def mndwi(green, swir1):
    return (green - swir1) / (green + swir1 + EPS)

def ndre(nir, re1):
    return (nir - re1) / (nir + re1 + EPS)

# %% [markdown]
# ## 4. Build features for a single split (train or test)

# %%
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame of engineered features (no ID, no lat/lon, no label)."""
    feats = {}

    # ── Tier 1: spectral indices per month ───────────────────────────────────
    for m in MONTHS:
        g   = df[f"green_{m}"]
        r   = df[f"red_{m}"]
        n   = df[f"nir_{m}"]
        na  = df[f"nira_{m}"]
        re1 = df[f"re1_{m}"]
        s1  = df[f"swir1_{m}"]
        s2  = df[f"swir2_{m}"]
        vh  = df[f"VH_{m}"]
        vv  = df[f"VV_{m}"]

        feats[f"ndvi_{m}"]   = ndvi(n, r)
        feats[f"ndwi_{m}"]   = ndwi(g, n)
        feats[f"mndwi_{m}"]  = mndwi(g, s1)
        feats[f"ndre_{m}"]   = ndre(n, re1)
        feats[f"sar_ratio_{m}"] = safe_ratio(vh, vv)   # cross-pol ratio

    # ── Tier 2: temporal aggregates per band ─────────────────────────────────
    for band in BANDS:
        cols = [f"{band}_{m}" for m in MONTHS]
        vals = df[cols]

        feats[f"{band}_mean"]   = vals.mean(axis=1)
        feats[f"{band}_std"]    = vals.std(axis=1)
        feats[f"{band}_min"]    = vals.min(axis=1)
        feats[f"{band}_max"]    = vals.max(axis=1)
        feats[f"{band}_range"]  = vals.max(axis=1) - vals.min(axis=1)
        feats[f"{band}_cv"]     = vals.std(axis=1) / (vals.mean(axis=1).abs() + EPS)
        # Percentiles
        feats[f"{band}_p10"]    = np.percentile(vals, 10, axis=1)
        feats[f"{band}_p90"]    = np.percentile(vals, 90, axis=1)

    # ── Tier 2b: seasonal aggregates ─────────────────────────────────────────
    # Wet / growing season = months 04-09; dry = 10-03
    wet_months = ["04", "05", "06", "07", "08", "09"]
    dry_months = ["10", "11", "12", "01", "02", "03"]

    for band in BANDS:
        wet_cols = [f"{band}_{m}" for m in wet_months]
        dry_cols = [f"{band}_{m}" for m in dry_months]
        feats[f"{band}_wet_mean"] = df[wet_cols].mean(axis=1)
        feats[f"{band}_dry_mean"] = df[dry_cols].mean(axis=1)
        # Seasonal contrast (wet - dry) / (wet + dry) — ratio normalizes drift
        wet = feats[f"{band}_wet_mean"]
        dry = feats[f"{band}_dry_mean"]
        feats[f"{band}_season_contrast"] = (wet - dry) / (wet.abs() + dry.abs() + EPS)

    # ── Tier 2c: temporal aggregates on the indices ───────────────────────────
    for idx_name in ["ndwi", "mndwi", "ndvi", "ndre", "sar_ratio"]:
        idx_cols = [f"{idx_name}_{m}" for m in MONTHS]
        idx_vals = pd.concat([feats[c] for c in idx_cols], axis=1)
        feats[f"{idx_name}_mean"] = idx_vals.mean(axis=1)
        feats[f"{idx_name}_std"]  = idx_vals.std(axis=1)
        feats[f"{idx_name}_min"]  = idx_vals.min(axis=1)
        feats[f"{idx_name}_max"]  = idx_vals.max(axis=1)
        feats[f"{idx_name}_range"] = idx_vals.max(axis=1) - idx_vals.min(axis=1)
        feats[f"{idx_name}_cv"]   = idx_vals.std(axis=1) / (idx_vals.mean(axis=1).abs() + EPS)
        # Month of peak / trough for key indices (temporal position)
        feats[f"{idx_name}_argmax"] = idx_vals.values.argmax(axis=1).astype(float)
        feats[f"{idx_name}_argmin"] = idx_vals.values.argmin(axis=1).astype(float)

    # ── Tier 2d: temporal trend (linear regression slope across 12 months) ───
    # Captures whether signal is rising or falling across the year.
    # Ponds: flat trend in water-sensitive bands (stable water year-round).
    month_idx = np.arange(12, dtype=float)
    month_idx_centered = month_idx - month_idx.mean()
    denom = (month_idx_centered ** 2).sum()

    for band in BANDS:
        cols = [f"{band}_{m}" for m in MONTHS]
        vals = df[cols].values
        # Least-squares slope for each row
        centered = vals - vals.mean(axis=1, keepdims=True)
        slope = (centered * month_idx_centered).sum(axis=1) / denom
        feats[f"{band}_trend"] = slope

    for idx_name in ["ndwi", "mndwi", "ndvi", "ndre"]:
        idx_cols = [f"{idx_name}_{m}" for m in MONTHS]
        idx_vals = pd.concat([feats[c] for c in idx_cols], axis=1).values
        centered = idx_vals - idx_vals.mean(axis=1, keepdims=True)
        slope = (centered * month_idx_centered).sum(axis=1) / denom
        feats[f"{idx_name}_trend"] = slope

    # ── Tier 3: per-location z-scoring of each band's time series ─────────────
    # Removes absolute amplitude (time-period sensitive) — keeps seasonal shape.
    for band in BANDS:
        cols = [f"{band}_{m}" for m in MONTHS]
        vals = df[cols]
        row_mean = vals.mean(axis=1)
        row_std  = vals.std(axis=1).clip(lower=EPS)
        z = vals.sub(row_mean, axis=0).div(row_std, axis=0)
        for m in MONTHS:
            feats[f"{band}_z{m}"] = z[f"{band}_{m}"].values

    # ── Tier 4: region (from KMeans clustering of lat/lon) ───────────────────
    feats["region"] = df["region"].values

    feat_df = pd.DataFrame(feats, index=df.index)
    return feat_df


# %%
print("Building train features...")
X_train = build_features(train_raw)
print("Building test features...")
X_test  = build_features(test_raw)

print(f"\nFeature matrix shape — train: {X_train.shape}, test: {X_test.shape}")

y_train = train_raw[TARGET]
groups  = train_raw["region"]

# %% [markdown]
# ## 5. Quick smell-test: RandomForest under multiple CV schemes
# Uses the actual competition metric: 0.6*F1 + 0.4*AUC.
#
# CV strategy note: we have only 2 pilot regions, so GroupKFold(5) is impossible.
# We use three schemes and compare them:
#   A) LeaveOneGroupOut (LOGO) — leave out one pilot region at a time (most honest geo split)
#   B) Fine spatial GroupKFold(5) on KMeans(k=10) sub-regions
#   C) StratifiedKFold(5) — naive baseline, likely optimistic

# %%
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

def competition_score(y_true, y_pred_binary, y_pred_proba):
    f1  = f1_score(y_true, y_pred_binary, zero_division=0)
    auc = roc_auc_score(y_true, y_pred_proba)
    return 0.6 * f1 + 0.4 * auc

def run_cv(cv_splitter, X, y, grp, label):
    rf = RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced",
                                 random_state=SEED, n_jobs=-1)
    fold_scores = []
    for fold, (tr_idx, val_idx) in enumerate(cv_splitter.split(X, y, grp)):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        rf.fit(X_tr, y_tr)
        y_pred = rf.predict(X_val)
        y_prob = rf.predict_proba(X_val)[:, 1]
        score = competition_score(y_val, y_pred, y_prob)
        f1    = f1_score(y_val, y_pred, zero_division=0)
        auc   = roc_auc_score(y_val, y_prob)
        fold_scores.append(score)
        print(f"  {label} fold {fold}: comp={score:.4f}  F1={f1:.4f}  AUC={auc:.4f}  "
              f"val_n={len(val_idx)}  val_pos={y_val.sum()}")
    mean, std = np.mean(fold_scores), np.std(fold_scores)
    print(f"  => {label}: {mean:.4f} +/- {std:.4f}\n")
    return mean, std, rf

# -- A: LeaveOneGroupOut on 2 pilot regions
logo = LeaveOneGroupOut()
score_logo, std_logo, rf_logo = run_cv(logo, X_train, y_train, groups, "LOGO-region")

# -- B: Fine spatial GroupKFold on KMeans(k=10) sub-regions
km10 = KMeans(n_clusters=10, n_init=10, random_state=SEED).fit(train_raw[GEO_COLS])
fine_groups = pd.Series(km10.labels_, index=train_raw.index)
gkf5 = GroupKFold(n_splits=5)
score_gkf, std_gkf, rf_gkf = run_cv(gkf5, X_train, y_train, fine_groups, "GroupKFold5-fine")

# -- C: StratifiedKFold (naive baseline)
skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
score_skf, std_skf, rf_skf = run_cv(skf5, X_train, y_train, y_train, "StratKFold5")

print("=== CV COMPARISON ===")
print(f"  LOGO (2 pilot regions): {score_logo:.4f} +/- {std_logo:.4f}  <- most conservative")
print(f"  GroupKFold5 (fine geo): {score_gkf:.4f} +/- {std_gkf:.4f}")
print(f"  StratKFold5 (naive):    {score_skf:.4f} +/- {std_skf:.4f}  <- likely optimistic")

# Use fine-geo GroupKFold model for importance analysis (best data efficiency)
rf = rf_gkf

# %% [markdown]
# ## 6. Feature importances

# %%
rf.fit(X_train, y_train)
imp = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\nTop 30 features by RF importance:")
print(imp.head(30))

# %% [markdown]
# ## 7. Save feature matrices

# %%
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
print("Saved X_train.csv and X_test.csv")
