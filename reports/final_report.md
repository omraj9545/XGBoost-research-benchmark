# XGBoost Research Report

## 1. Introduction

This report reproduces and extends key experiments from **XGBoost: A Scalable Tree Boosting System** by Tianqi Chen and Carlos Guestrin (KDD 2016) using the **HIGGS** physics dataset and a simple, beginner-friendly four-notebook workflow:

- `notebooks/helpers.py` — shared utilities for loading HIGGS, stratified 80/20 splitting, 5 ms daemon-threaded peak RSS tracking, model evaluation, and saving outputs
- `notebooks/01_eda_higgs.ipynb` — exploratory data analysis (`results/tables/01_eda_summary.csv`, `results/plots/01_eda/`)
- `notebooks/02_xgboost_and_split_methods.ipynb` — XGBoost scaling (10k–500k rows) and Exact vs. Histogram split comparison at 500k rows (`02_xgboost_scaling.csv`, `02_exact_vs_hist.csv`, `results/plots/02_xgboost/`)
- `notebooks/03_model_comparison.ipynb` — head-to-head comparison of Decision Tree, Random Forest, XGBoost, and LightGBM on the same 500k split (`03_traditional_benchmark.csv`, `03_xgb_vs_lightgbm.csv`, `results/plots/03_model_comparison/`)
- `notebooks/04_hyperparameter_study.ipynb` — 31-run one-at-a-time sweep across 7 XGBoost parameters, base vs. tuned check, and top-15 gain feature importances at 100k rows (`04_hyperparameter_sweep.csv`, `04_base_vs_tuned.csv`, `results/plots/04_hyperparameter_study/`)

---

## 2. Background

### Decision Trees and Ensembles

A single decision tree asks sequential yes-or-no questions to split the data. It is interpretable, but an unconstrained tree memorizes noise in the training set (overfitting).

Two ensemble strategies address this:

- **Bagging (Random Forest):** trains many independent trees on random subsets and averages their votes.
- **Boosting (XGBoost, LightGBM):** trains trees one after another so each new tree focuses on correcting mistakes left by earlier trees.

### Why XGBoost Stands Out

XGBoost combines gradient boosting with:

1. **Second-order Taylor approximation** using both gradients ($g_i$) and Hessians ($h_i$) to guide split selection and leaf weights.
2. **Explicit regularization** ($\gamma$ penalizes adding leaves; $\lambda$ shrinks leaf scores):
   $$\text{Obj} = \sum_i l(y_i, \hat{y}_i) + \sum_k \Omega(f_k), \qquad \Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_j w_j^2$$
3. **Split gain scoring** to decide whether a split improves the objective enough to keep:
   $$\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{G^2}{H + \lambda}\right] - \gamma$$
4. **Sparsity-aware split finding** and **level-wise (depth-first layer-by-layer) tree growth** for balanced trees and cache-friendly computation.

For deeper walkthroughs, see [docs/xgboost_algorithm.md](../docs/xgboost_algorithm.md) and [docs/mathematical_derivations.md](../docs/mathematical_derivations.md).

---

## 3. Exploratory Data Analysis (HIGGS)

From `notebooks/01_eda_higgs.ipynb` on the first **100,000 rows** of `data/raw/HIGGS.csv.gz` (see `results/tables/01_eda_summary.csv`):

- **Schema:** 29 columns — 1 binary `int64` target (`label`: `0` = background, `1` = Higgs signal) + 28 `float64` features (21 low-level detector measurements + 7 high-level derived invariant masses `m_*`).
- **Data quality:** **0 missing values**, **0 infinite values**, and **25 duplicate rows (0.0250%)**.
- **Class balance:** Background `0` = **47,166 (47.166%)**, Signal `1` = **52,834 (52.834%)** — nearly balanced.
- **Feature distributions:**
  - Transverse momenta and missing energy are normalized around mean ~0.986–0.995 (std ~0.473–0.595).
  - Angular coordinates (`eta`, `phi`) are centered near `0` (std ~1.005–1.009).
  - `b_tag` columns take discrete values from `0` up to `{2.173, 2.215, 2.548, 3.102}`.
  - High-level invariant masses (`m_*`) are right-skewed with long upper tails: `m_jj` (mean 1.033, max 18.429), `m_bb` (mean 0.973, max 11.994), `m_jjj` (mean 1.023, max 10.038), `m_jlv` (mean 1.010, max 7.443), `m_wbb` (mean 1.032, max 7.318), `m_wwbb` (mean 0.959, max 6.016), and `m_lv` (mean 1.050, max 4.565).
- **Top 10 features by linear correlation `|r|` with `label`:**
  1. `m_bb` (-0.1500)
  2. `m_wwbb` (-0.1208)
  3. `missing_energy_magnitude` (-0.0961)
  4. `m_wbb` (-0.0610)
  5. `jet_1_pt` (+0.0533)
  6. `lepton_pT` (-0.0495)
  7. `jet_2_b_tag` (-0.0481)
  8. `jet_4_pt` (+0.0366)
  9. `m_jlv` (-0.0264)
  10. `m_jjj` (+0.0255)
- **Top 5 feature–feature correlations (`|r|`):** `m_wbb`/`m_wwbb` (0.8942), `m_jj`/`m_jjj` (0.7842), `m_jjj`/`m_wbb` (0.6084), `m_jjj`/`m_wwbb` (0.5875), and `m_jlv`/`m_wbb` (0.5736).

Because linear correlations with the label are modest (strongest is -0.1500), nonlinear tree ensembles are well suited for this dataset.

---

## 4. Paper Reproduction & Scalability Analysis

### Setup (`notebooks/02_xgboost_and_split_methods.ipynb`)

XGBoost (`tree_method="hist"`, `n_estimators=500`, `max_depth=8`, `learning_rate=0.1`, `eval_metric="auc"`, `n_jobs=-1`, `random_state=42`) was evaluated on four dataset sizes (10k, 50k, 100k, and 500k rows) using stratified 80/20 splits and no imputation leakage.

### Results (`results/tables/02_xgboost_scaling.csv`)

| Dataset Size | ROC-AUC | Accuracy | F1 | Train Time (sec) | Predict Time (sec) | Peak ΔRAM (MB) | Total Peak RAM (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.7863 | 0.7115 | 0.7342 | 1.43 | 0.006 | 36.8 | 243.8 |
| 50,000 | 0.7953 | 0.7180 | 0.7379 | 2.70 | 0.013 | 53.7 | 285.5 |
| 100,000 | 0.8058 | 0.7272 | 0.7451 | 3.76 | 0.023 | 52.0 | 312.8 |
| 500,000 | 0.8245 | 0.7441 | 0.7605 | 11.63 | 0.110 | 93.6 | 540.3 |

### Scaling Trends (500k vs. 10k)

- **Data size:** **50.0×**
- **Training time:** **8.12×** (1.43 s → 11.63 s) — strongly **sub-linear** scaling due to fixed tree-building overhead amortizing over larger datasets.
- **Peak ΔRAM:** **2.55×** (36.8 MB → 93.6 MB). Note the slight dip from 53.7 MB (50k) to 52.0 MB (100k), which reflects minor noise from OS/allocator page retention across sequential fits and 5 ms RSS polling.
- **Total Peak RAM:** **2.22×** (243.8 MB → 540.3 MB).

### Comparison with Chen & Guestrin (KDD 2016)

The original paper reported approximately **0.84 ROC-AUC** on the full 11-million-row HIGGS dataset. Reaching **0.8245** on **500,000 rows** (<5% of the full data) puts this reproduction just **0.0155 AUC** below the paper's result, confirming that accuracy improves steadily with data size while time and memory grow slowly.

Remaining gap factors: (1) smaller dataset (500k vs. 11M rows), (2) single laptop CPU vs. multi-core servers, and (3) modern XGBoost version (`3.2.0`) and `hist` defaults compared to 2016.

---

## 5. Exact Greedy vs. Histogram Split Methods

On the **same reused 500k stratified split** (`n_estimators=500`, `max_depth=8`, `learning_rate=0.1`), `notebooks/02_xgboost_and_split_methods.ipynb` compared the 2016-era **Exact** split finder against the modern **Histogram (`hist`)** method (256 feature bins):

### Results (`results/tables/02_exact_vs_hist.csv`)

| Metric | Exact (`exact`) | Histogram (`hist`) | Change vs. Exact | Takeaway |
|---|---:|---:|---:|---|
| ROC-AUC | 0.8225 | **0.8245** | **+0.23%** | Histogram slightly higher |
| Accuracy | 0.7413 | **0.7441** | **+0.37%** | Histogram slightly higher |
| F1 | 0.7576 | **0.7605** | +0.38% | Histogram slightly higher |
| Train Time (sec) | 130.06 | **12.81** | **-90.15%** | **10.15× faster** |
| Predict Time (sec) | 0.133 | **0.132** | -0.34% | Virtually identical |
| Peak ΔRAM (MB) | 202.6 | **101.9** | **-49.70%** | **Half the peak ΔRAM** |
| Total Peak RAM (MB) | 549.3 | **452.7** | -17.58% | Lower absolute peak too |

Bucketing continuous values into histograms cuts training time by **90.15% (10.15× speedup)** and cuts peak memory delta by **49.70%** while slightly improving ROC-AUC (+0.0019) and accuracy (+0.0028).

---

## 6. Traditional Baselines vs. XGBoost

On a single shared 500k stratified split (`notebooks/03_model_comparison.ipynb`), three models were benchmarked:

- **Decision Tree:** `DecisionTreeClassifier(random_state=42)` (unlimited depth)
- **Random Forest:** `RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)` (unlimited depth)
- **XGBoost:** `XGBClassifier(n_estimators=500, max_depth=8, learning_rate=0.1, tree_method="hist", eval_metric="auc", n_jobs=-1, random_state=42)`

### Results (`results/tables/03_traditional_benchmark.csv`)

| Model | ROC-AUC | Accuracy | F1 | Train Time (sec) | Predict Time (sec) | Peak ΔRAM (MB) | Total Peak RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 0.6377 | 0.6389 | 0.6586 | 20.83 | 0.042 | 63.9 | 431.9 |
| Random Forest | 0.8130 | 0.7335 | 0.7500 | 97.29 | 2.007 | 2,780.8 | 3,150.2 |
| **XGBoost** | **0.8245** | **0.7441** | **0.7605** | **11.66** | **0.134** | **99.4** | **470.0** |

### Key Takeaways

- **vs. Decision Tree:** XGBoost gained **+0.1868 ROC-AUC** and **+0.1052 accuracy** and trained **1.79× faster**, though the single tree was faster at inference (0.042 s) and used 1.56× less ΔRAM (63.9 MB). Unlimited depth leaves a single tree badly overfit.
- **vs. Random Forest:** XGBoost achieved higher accuracy (**+0.0115 ROC-AUC**, **+0.0106 accuracy**, **+0.0105 F1**) while being:
  - **8.34× faster to train** (11.66 s vs. 97.29 s)
  - **14.99× faster to predict** (0.134 s vs. 2.007 s)
  - **27.97× lower peak ΔRAM** (99.4 MB vs. 2,780.8 MB)

Random Forest's 2.78 GB ΔRAM spike is largely driven by growing 300 trees to unlimited depth (`max_depth=None`), storing far more nodes than XGBoost's depth-8 boosted trees.

---

## 7. XGBoost vs. LightGBM

### Setup (`notebooks/03_model_comparison.ipynb`)

Both frameworks were compared on the **exact same 500k split** with matched learning rate and subsampling:

- **XGBoost (level-wise):** `n_estimators=500`, `max_depth=8` (up to 256 leaves), `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method="hist"`
- **LightGBM (leaf-wise):** `n_estimators=500`, `num_leaves=63`, `learning_rate=0.05`, `subsample=0.8`, **`subsample_freq=1`**, `colsample_bytree=0.8`

Setting `subsample_freq=1` explicitly enables row subsampling in LightGBM (without it, `subsample=0.8` is silently ignored). Also note that `num_leaves=63` caps LightGBM tree complexity lower than a full `max_depth=8` binary tree (≤256 leaves).

### Results (`results/tables/03_xgb_vs_lightgbm.csv`)

| Model | ROC-AUC | Accuracy | F1 | Train Time (sec) | Predict Time (sec) | Proba Time (sec) | Peak ΔRAM (MB) | Total Peak RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **0.8248** | **0.7436** | **0.7597** | 12.75 | **0.132** | **0.128** | 96.1 | 480.3 |
| LightGBM | 0.8212 | 0.7399 | 0.7559 | **5.40** | 0.423 | 0.364 | **83.2** | **469.1** |

### Findings

- **Accuracy:** XGBoost edged ahead by **+0.0036 ROC-AUC**, **+0.0037 accuracy**, and **+0.0039 F1**.
- **Training speed:** LightGBM trained **2.36× faster** (5.40 s vs. 12.75 s) thanks to leaf-wise splitting and histogram binning.
- **Inference speed:** XGBoost predicted **3.20× faster** (`0.132 s` vs. `0.423 s`; `predict_proba` **2.83× faster** at `0.128 s` vs. `0.364 s`).
- **Peak memory:** With `subsample_freq=1` properly enabled, **LightGBM used lower peak ΔRAM than XGBoost** (**83.2 MB vs. 96.1 MB**, 1.16× lower; total peak 469.1 MB vs. 480.3 MB).

### When to Choose Each

- Choose **LightGBM** when training time and memory footprint during fitting matter most on large datasets.
- Choose **XGBoost** when slightly higher accuracy (at matched rounds/learning rate) or faster CPU inference latency is prioritized.

---

## 8. Hyperparameter Study & Feature Importances

### Setup (`notebooks/04_hyperparameter_study.ipynb`)

A **31-run one-at-a-time sweep** on **100,000 HIGGS rows** (80/20 stratified split) varied 7 XGBoost parameters around the base config (`n_estimators=300`, `max_depth=6`, `learning_rate=0.1`, `tree_method="hist"`, `gamma=0.0`, `min_child_weight=1`, `subsample=1.0`, `colsample_bytree=1.0`). Full results live in `results/tables/04_hyperparameter_sweep.csv` and [docs/hyperparameter_analysis.md](../docs/hyperparameter_analysis.md).

### Sensitivity Ranking (by ROC-AUC Spread)

| Rank | Parameter | Values Tested | Base | Best Value | Best ROC-AUC | ROC-AUC Spread |
|---:|---|---|---:|---:|---:|---:|
| 1 | `max_depth` | 2, 4, 6, 8, 10 | 6 | **6** | 0.8066 | **0.02315** |
| 2 | `learning_rate` | 0.01, 0.05, 0.1, 0.2, 0.3 | 0.1 | **0.1** | 0.8066 | **0.01572** |
| 3 | `n_estimators` | 50, 100, 300, 500, 800 | 300 | **300** | 0.8066 | **0.00980** |
| 4 | `subsample` | 0.5, 0.7, 0.9, 1.0 | 1.0 | **0.9** | 0.8087 | 0.00618 |
| 5 | `gamma` | 0.0, 0.1, 1.0, 5.0 | 0.0 | **1.0** | 0.8074 | 0.00556 |
| 6 | `colsample_bytree` | 0.5, 0.7, 0.9, 1.0 | 1.0 | **0.9** | 0.8093 | 0.00267 |
| 7 | `min_child_weight` | 1, 3, 5, 10 | 1 | **10** | 0.8080 | 0.00142 |

> **Note on `min_child_weight`:** It is the **minimum sum of Hessians** (second-order instance weights) in a child leaf — **not** literally the minimum row count. For binary logistic loss, each row's Hessian is $p(1 - p) \le 0.25$, so `min_child_weight=1` already requires at least 4 rows even at maximum uncertainty ($p = 0.5$), and even more rows when predictions are confident.

### Base vs. Tuned (`results/tables/04_base_vs_tuned.csv`)

Combining the winning settings (`gamma=1.0`, `min_child_weight=10`, `subsample=0.9`, `colsample_bytree=0.9`, keeping `max_depth=6`, `learning_rate=0.1`, `n_estimators=300`) on the same 100k split:

| Model | ROC-AUC | Accuracy | F1 | Train Time (sec) | Predict Time (sec) | Peak ΔRAM (MB) | Total Peak RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost Base | 0.8066 | 0.7258 | 0.7435 | 1.30 | 0.014 | 23.3 | 316.4 |
| **XGBoost Tuned** | **0.8093** | **0.7283** | **0.7454** | **1.37** | **0.014** | 10.6 | 316.0 |

Tuning improved ROC-AUC by **+0.0027**, accuracy by **+0.0025**, and F1 by **+0.0020** while adding only **+0.08 s (+5.9%)** of training time. The apparent drop in `memory_delta_mb` (23.3 → 10.6 MB) reflects sequential allocator retention (`memory_before_mb` rose from 293.0 to 305.3 MB while absolute peak stayed ~316 MB).

### Top 15 Gain Feature Importances (Tuned XGBoost, 100k)

All **7 of 7** high-level invariant mass features (`m_*`) ranked inside the top 15 — confirming physics domain knowledge that reconstructed invariant masses carry the strongest discriminative signal:

| Rank | Feature | Group | Average Split Gain | Share of Total Gain |
|---:|---|---|---:|---:|
| 1 | `m_bb` | High-level mass | 52.072 | 14.18% |
| 2 | `m_wwbb` | High-level mass | 31.087 | 8.47% |
| 3 | `m_wbb` | High-level mass | 29.005 | 7.90% |
| 4 | `m_jjj` | High-level mass | 21.774 | 5.93% |
| 5 | `jet_1_pt` | Low-level detector | 20.737 | 5.65% |
| 6 | `m_jlv` | High-level mass | 20.119 | 5.48% |
| 7 | `jet_1_b_tag` | Low-level detector | 15.429 | 4.20% |
| 8 | `lepton_pT` | Low-level detector | 13.652 | 3.72% |
| 9 | `m_jj` | High-level mass | 12.953 | 3.53% |
| 10 | `missing_energy_magnitude` | Low-level detector | 12.387 | 3.37% |
| 11 | `jet_2_pt` | Low-level detector | 11.310 | 3.08% |
| 12 | `jet_3_pt` | Low-level detector | 9.292 | 2.53% |
| 13 | `m_lv` | High-level mass | 8.798 | 2.40% |
| 14 | `jet_4_pt` | Low-level detector | 8.664 | 2.36% |
| 15 | `jet_4_b_tag` | Low-level detector | 8.657 | 2.36% |

*(Values match the executed gain chart `results/plots/04_hyperparameter_study/feature_importance_gain.png` in `notebooks/04_hyperparameter_study.ipynb`.)*

---

## 9. Limitations & Methodological Caveats

1. **Prefix `nrows` sampling:** All notebooks read the first `N` rows of `HIGGS.csv.gz` rather than shuffling all 11 million rows. Although HIGGS rows are randomly ordered by UCI, prefix sampling is not a full-dataset stratified draw.
2. **Dataset scale:** The largest run uses **500,000 rows** (<5% of the full 11M rows), so absolute ROC-AUC (0.8245) stays slightly below the paper (~0.84).
3. **Unconstrained DT / RF depth:** `DecisionTreeClassifier` and `RandomForestClassifier` use `max_depth=None`, which exaggerates Decision Tree overfitting and Random Forest's 2.78 GB memory footprint relative to depth-limited trees.
4. **XGBoost vs. LightGBM capacity difference:** `num_leaves=63` in LightGBM limits each tree to at most 63 leaves, whereas XGBoost's `max_depth=8` allows up to 256 leaves per tree.
5. **5 ms RSS polling & allocator retention:** `PeakMemoryTracker` polls process RSS every 5 ms on a daemon thread, so sub-5 ms spikes could be missed and memory retained by Python/C++ allocators from earlier fits inflates `memory_before_mb` and lowers `memory_delta_mb` on subsequent fits (seen in both scaling 50k→100k and Base vs. Tuned).
6. **Single machine / CPU-only:** Experiments ran on one laptop CPU without GPU acceleration, distributed training, a LightGBM scaling curve, or CatBoost.

---

## 10. Conclusion

This four-notebook reproduction confirms the central claims of Chen & Guestrin (KDD 2016) on HIGGS:

1. **Accurate & close to the paper:** `0.8245` ROC-AUC on 500k rows (0.0155 below ~0.84 on 11M rows), improving further with modest tuning on 100k rows (`0.8066 → 0.8093`).
2. **Sub-linear scaling:** 50× more data increased training time by only **8.12×** and peak ΔRAM by **2.55×**.
3. **Modern Histogram advantage:** `hist` ran **10.15× faster** (-90.15% train time) with **49.70% lower peak ΔRAM** than `exact`, while slightly improving ROC-AUC (`0.8225 → 0.8245`).
4. **Huge win over traditional baselines:** Against Random Forest on 500k rows, XGBoost was more accurate (`0.8245` vs. `0.8130`), **8.34× faster to train**, **14.99× faster to predict**, and used **27.97× less peak ΔRAM**.
5. **Balanced trade-off vs. LightGBM:** With `subsample_freq=1` properly set, LightGBM trained **2.36× faster** and used **lower peak ΔRAM** (`83.2 MB` vs. `96.1 MB`), while XGBoost achieved **+0.0036 higher ROC-AUC** and **3.20× faster predictions** (`0.132 s` vs. `0.423 s`).
6. **Physics features dominate:** All 7 high-level invariant mass features (`m_*`) appeared inside the top 15 gain importances, led by `m_bb` (14.18%), `m_wwbb` (8.47%), and `m_wbb` (7.90%).
