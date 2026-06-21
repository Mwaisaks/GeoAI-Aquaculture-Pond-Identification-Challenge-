# GeoAI Aquaculture Pond Identification — Project Plan

## Competition recap
- **Task:** binary classification — aquaculture pond (1) vs other (0), one row per 10m x 10m patch
- **Data:** 963 train / 858 test rows, two pilot regions, 12 monthly composites x 12 bands
  (Sentinel-1 SAR: VH, VV | Sentinel-2 optical: blue, green, red, re1, re2, re3, nir, nira, swir1, swir2)
  = 144 raw features. lon/lat present but **banned as model features** (geo-locating only).
- **Core challenge:** train and test come from *different time periods* — a domain-shift
  problem, not a standard IID classification task.
- **Metric:** 0.6 x F1 + 0.4 x ROC-AUC. Must submit both a binary target (fixed 0.5
  threshold — manual threshold tuning is forbidden) and a probability.
- **Phase 2 (35% of final score):** top 5 get a code review — reproducibility, clarity of
  workflow, and explanation of how the time-shift challenge was handled.
- **Constraints:** open-source only, Python or GEE JS, no AutoML, max 1,000 samples/region,
  seeded and fully reproducible end-to-end.
- **Deadlines:** enrolment closes Aug 7, 2026 · challenge closes Aug 16, 2026.
- **Submission format:** `ID, TargetF1 (binary 0/1), TargetRAUC (probability)`

---

## What we know from EDA (Phase 1 — COMPLETE)

### Data basics
- No missing values in either file.
- 144 raw features: 12 bands × 12 months (`{band}_{MM}` naming, e.g. `VH_01` … `swir2_12`).
- 10 optical bands (blue, green, red, re1, re2, re3, nir, nira, swir1, swir2) + 2 SAR (VH, VV).

### Target balance
- Train label balance: **59.2% non-pond (0) / 40.8% pond (1)** — moderately imbalanced.
- Critical: the two training regions have radically different pond prevalences (see below).

### Two pilot regions — VERY different label distributions
| Region | n (train) | Pond % | lat range | lon range |
|--------|-----------|--------|-----------|-----------|
| Region A (western) | 321 | **4%** | [39.10, 40.17] | [48.05, 48.86] |
| Region B (eastern) | 642 | **59%** | [39.06, 40.10] | [48.31, 49.18] |

- The overall 40.8% pond rate is a **mixture artifact** — not representative of either region alone.
- Test also has two regions (n=700, n=158). Test extends slightly westward (lon 47.56–48.05)
  beyond train coverage — **spatial + temporal extrapolation**.
- **Implication:** Random k-fold CV will be badly misleading. GroupKFold by region is mandatory.

### Domain shift (KS test + adversarial validation)
- **Adversarial AUC = 0.683 ± 0.17** — moderate shift, not catastrophic (would be ~1.0 if extreme).
- Shift is concentrated in **months 08–10** (late summer / fall) and month **05** for VH SAR.
- Top shifted features: `red_09`, `red_08`, `blue_08`, `blue_09`, `swir2_09`, `VH_05`, `re3_08`.
- No single feature has KS stat > 0.3; mean KS = 0.134 — manageable with good engineering.

### Key predictors (correlation with label)
Ponds (label=1) have:
- **Much lower NIR, nira, re2, re3** in months 06–09 (water absorbs NIR strongly) — r ≈ −0.60 to −0.62
- **Lower VH SAR** in months 06–08 (calm water = specular reflection away from sensor) — r ≈ −0.57 to −0.60
- **Lower SWIR1** in months 04–09 (water absorbs SWIR) — r ≈ −0.54 to −0.59
- **Higher green** in months 01, 11 (winter green signal — unusual, worth investigating) — r ≈ +0.61, +0.57

### Feature variance patterns
- Highest variance (most information): `nira_08`, `nir_08`, `re3_08`, `nira_09`, `nir_09` — summer NIR
- Lowest variance: VV SAR bands (VV_03, VV_05, VV_06, etc.) — VH is more discriminative than VV

---

## Phase 0 — Environment & repo setup
- [x] Data confirmed at `data/Train.csv`, `data/Test.csv`, `data/SampleSubmission.csv`
- [ ] `requirements.txt` (pandas, numpy, scikit-learn, lightgbm, xgboost, scipy, matplotlib, seaborn, optuna)
- [ ] `.gitignore` (raw data, model binaries, `*.png`, `*.csv` outputs)
- [ ] Shared seed/config utility (single SEED used everywhere)

## Phase 1 — EDA & shift diagnosis ✅
- [x] Schema confirmed: 144 features, `{band}_{MM}` naming
- [x] No missing values
- [x] Target balance: 59.2% / 40.8%
- [x] Two pilot regions with radically different pond prevalences (4% vs 59%)
- [x] KS shift report: shift concentrated in months 08–10, max KS = 0.258
- [x] Adversarial validation AUC = 0.683 — moderate shift confirmed
- [x] Top predictors: NIR/nira/re2/re3 and VH in months 06–09
- [x] Decision: model regions **jointly** (too few samples to split, add region as a feature)

## Phase 2 — Feature engineering
Priority: build shift-robust features. Raw values in months 08–10 are both most predictive
AND most shifted — must transform them.

### Tier 1 — Water / spectral indices (shift-robust because they are ratios)
- **NDWI** = (green − nir) / (green + nir) per month — positive for water, negative for veg
- **MNDWI** = (green − swir1) / (green + swir1) per month — better water/shadow separation
- **NDVI** = (nir − red) / (nir + red) per month — ponds should be negative / near-zero
- **NDRE** = (nir − re1) / (nir + re1) per month — distinguishes ponds from crops
- **SAR cross-pol ratio** = VH / VV per month — texture & roughness, ratio normalizes drift

### Tier 2 — Temporal aggregates (shift-robust because they summarize full time series)
- Per-band: **mean, std, min, max, median** across all 12 months
- **Temporal stability** = std / mean per band (coefficient of variation) — ponds are stable water
- **Wet vs dry season mean** — e.g., months 05–09 vs 10–04
- **NDWI_monthly_mean** and **NDWI_monthly_std** — captures seasonal water signal variation

### Tier 3 — Per-location normalization (further reduces temporal drift)
- Z-score each pixel's 12-month series for each band relative to its own mean/std
- This removes absolute level differences (which are time-period-sensitive) leaving only
  shape/pattern (which should be stable across years for the same surface type)

### Tier 4 — Region feature
- KMeans(k=2) cluster assignment on lat/lon — encode as binary feature
- Region is derived from geometry, not banned (lon/lat themselves are banned)

### Features to exclude or deprioritize
- Raw `{band}_{08}`, `{band}_{09}`, `{band}_{10}` should NOT be used alone as raw features
  (highest shift, months 08–10). Use as part of temporal aggregates or as indices only.
- VV SAR raw values (low variance, less discriminative than VH)

- [ ] Build `02_feature_engineering.py` implementing all tiers above
- [ ] RandomForest smell-test on engineered features (F1 + AUC, 5-fold GroupKFold by region)
- [ ] Cross-reference importance vs. shift — drop if both low-importance AND high-shift
- [ ] Freeze feature config before Phase 3

## Phase 3 — Validation strategy (**do this before serious modeling**)
- [ ] **Primary CV:** GroupKFold(n_splits=5) by KMeans region — prevents data leakage across regions
- [ ] **Adversarial-weighted fold:** hold out the train subset most "test-like" (highest
      adversarial classifier score) as a validation proxy for the temporal gap
- [ ] Compare random KFold vs. GroupKFold vs. adversarial-fold CV — quantify the gap
- [ ] Pick one trusted CV scheme used for ALL modeling decisions from this point on

## Phase 4 — Baseline modeling
- [ ] Logistic regression with L2 (interpretable, stable baseline)
- [ ] Random Forest (good with small data, handles non-linearity)
- [ ] LightGBM with class weighting (likely best single model given feature count)
- [ ] Score all under chosen CV on `0.6*F1 + 0.4*ROC-AUC` (the actual competition metric)
- [ ] Pick the baseline to beat

## Phase 5 — Calibration & fixed-threshold optimization
- [ ] Threshold is locked at 0.5 — levers are: class weighting, resampling, probability calibration
- [ ] Try Platt scaling and isotonic regression calibration
- [ ] Tune `class_weight` or `scale_pos_weight` to push well-calibrated probs near 0.5 boundary
- [ ] Evaluate calibration via reliability diagrams and Brier score

## Phase 6 — Model improvement / ensembling
- [ ] Hyperparameter tuning with Optuna (small data — use conservative search, ≤100 trials)
- [ ] Feature selection pass: drop features that are both low-importance AND high-shift
- [ ] Try simple ensembles: RF + LightGBM average, then stacking
- [ ] Re-check adversarial AUC on final feature set — want it closer to 0.5

## Phase 7 — Submission pipeline
- [ ] One end-to-end script: `data/Train.csv` + `data/Test.csv` → `submission.csv`
      (`ID, TargetF1, TargetRAUC`)
- [ ] Verify format matches `data/SampleSubmission.csv` exactly
- [ ] Submit early for public LB signal (10/day, 300 total) — but don't overfit to LB
- [ ] Keep a submission log: what changed, public F1/AUC, date

## Phase 8 — Documentation (35% of final score)
- [ ] README / notebook: domain-shift problem, feature design rationale, validation choice,
      what was tried and discarded, reproducibility instructions
- [ ] Confirm one-command run: raw CSVs → submission.csv, seeded, deterministic

## Phase 9 — Iterate & monitor
- [ ] Watch discussion board for clarifications (especially on "different time periods" claim)
- [ ] Re-check shift diagnosis as LB feedback arrives
- [ ] Pick final 2 submissions before close

---

## Key risks
- Small training set (963 rows) × high feature count → real overfitting risk, especially
  naive random CV. GroupKFold by region is mandatory.
- Region A has only 13 ponds — very few positive examples from that region.
  Model may learn Region B's pond signature and fail on Region A.
- Public LB is 30% of test and may mislead on a shift-heavy problem — trust CV over LB.
- Locked 0.5 threshold: calibration matters more than usual. A model that predicts 0.4
  for a true pond will get it wrong despite correct ranking (AUC).
- Test extends into new geographic area (lon 47.56–48.05) not seen in training — spatial
  extrapolation on top of temporal extrapolation.
- Summer/fall months (08–10) are simultaneously the most predictive AND most shifted —
  raw use will overfit to the training time period.

## Immediate next steps
1. **Phase 2:** Build `02_feature_engineering.py` with all tier 1–3 features
2. **Phase 3:** Implement GroupKFold CV and adversarial-weighted fold, compare to random k-fold
3. **Phase 4:** Baseline modeling with all three model families under the chosen CV scheme
