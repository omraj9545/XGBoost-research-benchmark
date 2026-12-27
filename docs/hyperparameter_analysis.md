# Hyperparameter Analysis

This document explains each XGBoost setting tested in `notebooks/04_hyperparameter_study.ipynb`.

One setting was changed at a time while keeping all other settings the same.

The base settings were: `n_estimators=300`, `max_depth=6`, `learning_rate=0.1`, `tree_method="hist"`, `eval_metric="auc"`, `gamma=0.0`, `min_child_weight=1`, `subsample=1.0`, `colsample_bytree=1.0`.

A total of 100,000 rows of the HIGGS dataset (80/20 stratified split) were used for all 31 runs, saved to `results/tables/04_hyperparameter_sweep.csv`.

---

## What Is a Hyperparameter?

A hyperparameter is a setting chosen before training starts.

The model cannot learn these settings on its own.

These must be selected beforehand.

Choosing good settings can improve accuracy and speed.

---

## 1. Learning Rate

The learning rate controls how much each new tree changes the prediction.

A small learning rate means each tree changes the prediction a little.

A large learning rate means each tree changes the prediction a lot.

| Learning Rate | ROC-AUC | Accuracy | Train Time (sec) |
|---|---:|---:|---:|
| 0.01 | 0.7909 | 0.7154 | 1.66 |
| 0.05 | 0.8063 | 0.7263 | 1.56 |
| **0.10** | **0.8066** | **0.7258** | **1.41** |
| 0.20 | 0.7991 | 0.7213 | 1.38 |
| 0.30 | 0.7932 | 0.7180 | 1.18 |

### Findings

The best ROC-AUC (0.8066) came from a learning rate of 0.10 (0.05 was very close at 0.8063).

Very small learning rates (0.01) gave a worse score (0.7909) because 300 trees with tiny steps are not enough to learn the full pattern.

Very large learning rates (0.30) also gave a worse score (0.7932) because the model changes too fast and overshoots the best solution.

**ROC-AUC spread:** 0.01572 (#2 most sensitive parameter)
**Best setting: 0.1**

---

## 2. Max Depth

Max depth controls how many questions each tree can ask.

A shallow tree asks fewer questions and is simpler.

A deep tree asks many questions and is more complex.

| Max Depth | ROC-AUC | Accuracy | Train Time (sec) |
|---|---:|---:|---:|
| 2 | 0.7835 | 0.7077 | 0.60 |
| 4 | 0.8029 | 0.7226 | 0.84 |
| **6** | **0.8066** | **0.7258** | **1.20** |
| 8 | 0.8062 | 0.7267 | 2.12 |
| 10 | 0.8049 | 0.7218 | 4.17 |

### Findings

ROC-AUC improved strongly as depth increased from 2 (0.7835) to 6 (0.8066).

After depth 6, ROC-AUC slightly dropped while training time nearly doubled per step.

A tree of depth 10 took 4.17 seconds — **3.47× slower** than depth 6 (1.20 seconds) — and peaked at 177.3 MB ΔRAM.

**ROC-AUC spread:** 0.02315 (#1 most sensitive parameter)
**Best setting: 6** (best ROC-AUC with reasonable speed)

---

## 3. Number of Trees (`n_estimators`)

More trees means the model has more chances to fix mistakes.

But too many trees can make training slow and may start overfitting.

| Trees | ROC-AUC | Accuracy | Train Time (sec) |
|---|---:|---:|---:|
| 50 | 0.7968 | 0.7164 | 0.30 |
| 100 | 0.8032 | 0.7236 | 0.53 |
| **300** | **0.8066** | **0.7258** | **1.28** |
| 500 | 0.8060 | 0.7263 | 2.08 |
| 800 | 0.8046 | 0.7250 | 3.26 |

### Findings

Adding more trees helped up to 300 (0.8066 ROC-AUC).

After 300 trees, ROC-AUC declined slightly while training time kept growing.

800 trees took 3.26 seconds (2.55× slower than 300 trees) and scored 0.8046, showing mild overfitting past 300 rounds at `learning_rate=0.1`.

**ROC-AUC spread:** 0.00980 (#3 most sensitive parameter)
**Best setting: 300**

---

## 4. Gamma

Gamma is a minimum-loss-reduction penalty for adding new splits to a tree.

A higher gamma means the model needs stronger reasons to split, keeping trees simpler.

| Gamma | ROC-AUC | Accuracy | Train Time (sec) |
|---|---:|---:|---:|
| 0.0 | 0.8066 | 0.7258 | 1.31 |
| 0.1 | 0.8071 | 0.7269 | 1.33 |
| **1.0** | **0.8074** | **0.7269** | **1.14** |
| 5.0 | 0.8018 | 0.7209 | 0.81 |

### Findings

Small values of gamma (0.0 to 1.0) performed similarly, with `gamma=1.0` edging out the rest at 0.8074 ROC-AUC and slightly faster training (1.14 seconds).

A large gamma (5.0) hurt the score (0.8018) because the model was too strict about adding splits and stopped early (0.81 seconds).

**ROC-AUC spread:** 0.00556 (#5)
**Best setting: 1.0** (0.0–1.0 all perform well)

---

## 5. Min Child Weight

`min_child_weight` controls the **minimum sum of Hessians** (second-order instance weights) required in a child leaf before XGBoost allows a split.

It is **not** literally the minimum number of training rows in a leaf.

For binary logistic loss, each row's Hessian is `p * (1 - p)`, where `p` is the predicted probability:

- Its largest possible value is `0.25` (when `p = 0.5`, most uncertain).
- It gets much smaller when predictions are confident (close to `0` or `1`).

So `min_child_weight = 1` already requires at least `4` rows even when every row is at `p = 0.5` (`4 × 0.25 = 1`), and even more rows when predictions are confident.

A higher value makes splits stricter, leading to fewer, larger leaves.

This stops the tree from making overly specific decisions based on low-confidence or tiny regions of the data.

| Min Child Weight | ROC-AUC | Accuracy | Train Time (sec) |
|---|---:|---:|---:|
| 1 | 0.8066 | 0.7258 | 1.34 |
| 3 | 0.8077 | 0.7274 | 1.31 |
| 5 | 0.8074 | 0.7286 | 1.29 |
| **10** | **0.8080** | **0.7275** | **1.28** |

### Findings

All values of `min_child_weight` gave very similar scores (spread of only 0.00142).

The model was least sensitive to this setting on 100k HIGGS rows, though `min_child_weight=10` achieved the highest ROC-AUC (0.8080).

This may be because the HIGGS dataset has many rows, so most leaves already have enough total Hessian weight.

**ROC-AUC spread:** 0.00142 (#7 least sensitive parameter)
**Best setting: 10** (low sensitivity across 1–10)

---

## 6. Subsample

Subsample controls what fraction of the training rows each tree sees.

If `subsample = 0.7`, each tree is trained on 70% of the rows.

This adds randomness and can reduce overfitting.

| Subsample | ROC-AUC | Accuracy | Train Time (sec) |
|---|---:|---:|---:|
| 0.5 | 0.8025 | 0.7211 | 1.59 |
| 0.7 | 0.8070 | 0.7268 | 1.54 |
| **0.9** | **0.8087** | **0.7287** | **1.46** |
| 1.0 | 0.8066 | 0.7258 | 1.35 |

### Findings

`subsample=0.9` gave the best ROC-AUC (0.8087) and accuracy (0.7287).

Using all data (`1.0`) was slightly worse (0.8066), while aggressive subsampling (`0.5`) dropped ROC-AUC to 0.8025.

Lower subsample did not speed up training here (1.59 seconds at `0.5` vs 1.35 seconds at `1.0`) because sampling adds minor overhead per tree on 100k rows.

**ROC-AUC spread:** 0.00618 (#4)
**Best setting: 0.9**

---

## 7. Colsample Bytree

`colsample_bytree` controls what fraction of features (columns) each tree uses.

If `colsample_bytree = 0.7`, each tree picks 70% of the features at random.

This also adds randomness and helps reduce overfitting.

| Colsample Bytree | ROC-AUC | Accuracy | Train Time (sec) |
|---|---:|---:|---:|
| 0.5 | 0.8069 | 0.7256 | 1.27 |
| 0.7 | 0.8087 | 0.7309 | 1.29 |
| **0.9** | **0.8093** | **0.7299** | **1.32** |
| 1.0 | 0.8066 | 0.7258 | 1.35 |

### Findings

`colsample_bytree=0.9` gave the highest ROC-AUC (0.8093), while `0.7` gave the highest accuracy (0.7309) and 0.8087 ROC-AUC.

Using all features (`1.0`) was slightly worse (0.8066), confirming that modest random feature selection helps prevent overfitting.

**ROC-AUC spread:** 0.00267 (#6)
**Best setting: 0.9** (0.7–0.9 both improve over 1.0)

---

## Overall Summary

| Rank | Parameter | ROC-AUC Spread | Base | Best Value | Best ROC-AUC | Effect When Wrong |
|---:|---|---:|---:|---:|---:|---|
| 1 | `max_depth` | 0.02315 | 6 | 6 | 0.8066 | Too shallow underfits; too deep slows training up to 3.47× |
| 2 | `learning_rate` | 0.01572 | 0.1 | 0.1 | 0.8066 | Too small or too large both hurt ROC-AUC |
| 3 | `n_estimators` | 0.00980 | 300 | 300 | 0.8066 | Too few underfits; past 300 adds time with slight drop |
| 4 | `subsample` | 0.00618 | 1.0 | 0.9 | 0.8087 | Too low (0.5) hurts; mild randomness helps |
| 5 | `gamma` | 0.00556 | 0.0 | 1.0 | 0.8074 | Large gamma (5.0) prunes too aggressively |
| 6 | `colsample_bytree` | 0.00267 | 1.0 | 0.9 | 0.8093 | Modest feature sampling (0.7–0.9) improves generalization |
| 7 | `min_child_weight` | 0.00142 | 1 | 10 | 0.8080 | Low sensitivity across 1–10 |

## Base vs. Tuned Check (`results/tables/04_base_vs_tuned.csv`)

Combining the winning settings (`gamma=1.0`, `min_child_weight=10`, `subsample=0.9`, `colsample_bytree=0.9`) with `learning_rate=0.1`, `max_depth=6`, and `n_estimators=300` on the same 100k split:

| Model | ROC-AUC | Accuracy | F1 | Train Time (sec) | Predict Time (sec) | Peak ΔRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost Base | 0.8066 | 0.7258 | 0.7435 | 1.30 | 0.014 | 23.3 |
| **XGBoost Tuned** | **0.8093** | **0.7283** | **0.7454** | **1.37** | **0.014** | **10.6** |

The combined tuned configuration gained **+0.0027 ROC-AUC**, **+0.0025 accuracy**, and **+0.0020 F1** for only **+0.08 seconds (+5.9%)** of extra training time. (The lower `memory_delta_mb` on Tuned reflects OS/allocator page retention from the Base fit — absolute peak RSS stayed virtually identical at 316.4 MB vs 316.0 MB.)

### Key Lesson

XGBoost is most sensitive to **`max_depth`**, **`learning_rate`**, and **`n_estimators`**.

These three settings work together: if you lower the learning rate, you usually need more trees to compensate.

The other settings (`subsample`, `gamma`, `colsample_bytree`, `min_child_weight`) act as fine-tuning tools that still add a small, consistent boost when combined.
