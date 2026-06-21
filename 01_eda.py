"""
GeoAI Aquaculture Pond Identification Challenge - Exploratory Data Analysis
=============================================================================
Drop this into the `geo-ai` folder next to Train.csv / Test.csv /
SampleSubmission.csv. The "# %%" markers are VS Code / Antigravity
Python-extension cell delimiters - you can run each block independently
(Shift+Enter) without converting this to a .ipynb.

Why this script is shaped the way it is:
The central challenge here is that train and test come from DIFFERENT
TIME PERIODS. So beyond the usual EDA (shape, missing values, target
balance), this script spends real effort quantifying the train/test
distribution shift per feature (KS test + adversarial validation) since
that's what should drive feature engineering decisions next.
"""

# %% [markdown]
# ## 0. Setup

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import warnings
warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", 200)
pd.set_option("display.width", 200)
sns.set_theme(style="whitegrid")

DATA_DIR = "/home/mwaisaka/Desktop/Machine Learning/geo-ai/data"  # adjust if your CSVs live elsewhere relative to this script

# %% [markdown]
# ## 1. Load data

# %%
train = pd.read_csv(f"{DATA_DIR}/Train.csv")
test = pd.read_csv(f"{DATA_DIR}/Test.csv")
sample_sub = pd.read_csv(f"{DATA_DIR}/SampleSubmission.csv")

print(f"Train shape: {train.shape}")
print(f"Test shape:  {test.shape}")
print(f"Sample submission shape: {sample_sub.shape}")

# %% [markdown]
# ## 2. First look

# %%
train.head()

# %%
test.head()

# %%
sample_sub.head()

# %% [markdown]
# ## 3. Schema check - columns, dtypes, train vs test diff

# %%
print("Train columns:")
print(list(train.columns))
print("\nTest columns:")
print(list(test.columns))

train_only = set(train.columns) - set(test.columns)
test_only = set(test.columns) - set(train.columns)
print(f"\nColumns only in Train: {train_only}")
print(f"Columns only in Test:  {test_only}")

# %%
train.dtypes.value_counts()

# %%
# Auto-detect the target column (adjust manually if this guesses wrong)
target_candidates = [c for c in train.columns if c.lower() in
                      ("target", "label", "class", "pond", "y")]
print("Likely target column(s):", target_candidates)
TARGET = target_candidates[0] if target_candidates else None
print("Using TARGET =", TARGET)

# %% [markdown]
# ## 4. Identify ID / geo / feature columns
#
# Expecting: an ID column, latitude/longitude (banned as model features
# per the rules - geo-locating only), and ~12 monthly composites across
# Sentinel-1 (VH, VV) and Sentinel-2 optical bands.

# %%
id_cols = [c for c in train.columns if "id" in c.lower()]
geo_cols = [c for c in train.columns if c.lower() in ("lat", "latitude", "lon", "long", "longitude")]

print("ID columns:", id_cols)
print("Geo columns:", geo_cols)

non_feature_cols = set(id_cols) | set(geo_cols) | ({TARGET} if TARGET else set())
feature_cols = [c for c in train.columns if c not in non_feature_cols]
print(f"\n{len(feature_cols)} candidate feature columns")
print(feature_cols[:30], "..." if len(feature_cols) > 30 else "")

# %%
# Group feature columns by sensor (SAR vs optical) using regex on the name.
# Will likely need hand-tuning once we see the real column naming convention.
sar_pattern = re.compile(r"^(VH|VV)_", re.IGNORECASE)

sar_cols = [c for c in feature_cols if sar_pattern.search(c)]
optical_cols = [c for c in feature_cols if c not in sar_cols]

print(f"Likely SAR (Sentinel-1) columns ({len(sar_cols)}):")
print(sar_cols)
print(f"\nLikely optical (Sentinel-2) / other columns ({len(optical_cols)}):")
print(optical_cols)

# %% [markdown]
# ## 5. Missing values

# %%
missing_train = train.isna().mean().sort_values(ascending=False)
missing_test = test.isna().mean().sort_values(ascending=False)

print("Train - top missing columns:")
print(missing_train[missing_train > 0].head(20))
print("\nTest - top missing columns:")
print(missing_test[missing_test > 0].head(20))

# %% [markdown]
# ## 6. Target distribution - class imbalance check
#
# Brief states ponds are "a small fraction of all locations" - this is
# exactly why F1 (not accuracy) drives 60% of the leaderboard score.

# %%
if TARGET:
    print(train[TARGET].value_counts())
    print(train[TARGET].value_counts(normalize=True))

    fig, ax = plt.subplots(figsize=(4, 4))
    train[TARGET].value_counts().plot(kind="bar", ax=ax, color=["#4c72b0", "#dd8452"])
    ax.set_title("Target class balance")
    ax.set_xlabel(TARGET)
    ax.set_ylabel("count")
    plt.tight_layout()
    plt.savefig("target_balance.png", dpi=150)
    plt.show()

# %% [markdown]
# ## 7. Pilot region check
#
# Brief mentions two pilot regions. If there's no explicit region column,
# lat/lon clustering should reveal two geographic clusters - useful later
# for GroupKFold validation that mimics the train/test split better than
# plain random k-fold.

# %%
if geo_cols:
    lat_col = next((c for c in geo_cols if "lat" in c.lower()), None)
    lon_col = next((c for c in geo_cols if "lon" in c.lower()), None)
    if lat_col and lon_col:
        fig, ax = plt.subplots(figsize=(6, 6))
        if TARGET:
            for cls, grp in train.groupby(TARGET):
                ax.scatter(grp[lon_col], grp[lat_col], s=8, alpha=0.6, label=f"{TARGET}={cls}")
            ax.legend()
        else:
            ax.scatter(train[lon_col], train[lat_col], s=8, alpha=0.6)
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_title("Spatial distribution of training points")
        plt.tight_layout()
        plt.savefig("spatial_distribution.png", dpi=150)
        plt.show()

        # Quick region split via KMeans on lat/lon - sanity check for "two pilot regions"
        from sklearn.cluster import KMeans
        coords = train[[lat_col, lon_col]].dropna()
        km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(coords)
        print("KMeans region split (train):")
        print(pd.Series(km.labels_).value_counts())

# %% [markdown]
# ## 8. Feature distributions - train vs test (domain shift check)
#
# Most important section. Train/test come from different time periods,
# so for each feature we want to see whether train and test distributions
# visibly diverge. Big divergence = that feature is time-sensitive and
# risky to feed in raw; favor ratios/indices/temporal-stats instead.

# %%
numeric_features = [c for c in feature_cols if pd.api.types.is_numeric_dtype(train[c])]

# Sample a handful to plot first - swap in specific columns once schema is known
sample_feats = numeric_features[:6]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flat, sample_feats):
    sns.kdeplot(train[col].dropna(), ax=ax, label="train", fill=True, alpha=0.3)
    sns.kdeplot(test[col].dropna(), ax=ax, label="test", fill=True, alpha=0.3)
    ax.set_title(col, fontsize=9)
    ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig("train_vs_test_distributions.png", dpi=150)
plt.show()

# %%
# Quantify the shift with a KS test per feature - higher statistic /
# lower p-value = bigger train/test divergence on that feature.
from scipy.stats import ks_2samp

shift_report = []
for col in numeric_features:
    a = train[col].dropna()
    b = test[col].dropna()
    if len(a) > 5 and len(b) > 5:
        stat, p = ks_2samp(a, b)
        shift_report.append((col, stat, p))

shift_df = pd.DataFrame(shift_report, columns=["feature", "ks_stat", "p_value"])
shift_df = shift_df.sort_values("ks_stat", ascending=False)
print("Features with the largest train/test distribution shift:")
print(shift_df.head(20))

shift_df.to_csv("feature_shift_report.csv", index=False)

# %% [markdown]
# ## 9. Adversarial validation
#
# Train a simple classifier to distinguish train rows from test rows.
# If it succeeds well (AUC well above 0.5) it confirms a real distribution
# shift and tells us which features drive it - those are the features to
# neutralize via engineering (ratios, indices, temporal stats) rather than
# feed in raw.

# %%
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

adv_train = train[numeric_features].copy()
adv_test = test[numeric_features].copy()
adv_train["is_test"] = 0
adv_test["is_test"] = 1

adv_df = pd.concat([adv_train, adv_test], axis=0).fillna(-999)
X_adv = adv_df[numeric_features]
y_adv = adv_df["is_test"]

clf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42, n_jobs=-1)
scores = cross_val_score(clf, X_adv, y_adv, cv=5, scoring="roc_auc")
print(f"Adversarial validation AUC: {scores.mean():.3f} +/- {scores.std():.3f}")
print("(Close to 0.5 = train/test look similar. Near 1.0 = strong shift - expected here.)")

clf.fit(X_adv, y_adv)
importances = pd.Series(clf.feature_importances_, index=numeric_features).sort_values(ascending=False)
print("\nTop features driving the train/test shift:")
print(importances.head(20))

# %% [markdown]
# ## 10. Correlation with target (numeric features only)

# %%
if TARGET:
    corr_with_target = (
        train[numeric_features + [TARGET]]
        .corr()[TARGET]
        .drop(TARGET)
        .sort_values(key=abs, ascending=False)
    )
    print("Features most correlated with target:")
    print(corr_with_target.head(25))

# %% [markdown]
# ## 11. Summary statistics by class

# %%
if TARGET:
    summary = train.groupby(TARGET)[numeric_features].agg(["mean", "std"])
    summary.to_csv("class_conditional_stats.csv")
    print("Saved class-conditional summary stats to class_conditional_stats.csv")

# %% [markdown]
# ## 12. Data dictionary (quick reference for next steps)

# %%
data_dict = pd.DataFrame({
    "column": train.columns,
    "dtype": train.dtypes.astype(str).values,
    "n_missing_train": train.isna().sum().values,
    "pct_missing_train": train.isna().mean().values,
})
data_dict.to_csv("data_dictionary.csv", index=False)
print(data_dict)
