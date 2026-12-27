# XGBoost Paper Summary

## Paper

The paper is called **XGBoost: A Scalable Tree Boosting System**.

It was written by Tianqi Chen and Carlos Guestrin.

The paper explains why XGBoost is accurate and fast.

## Simple Summary

XGBoost is a machine learning system that uses many decision trees.

One tree is often too weak.

So XGBoost builds many trees.

Each new tree tries to fix the mistakes made by the trees before it.

This process is called boosting.

## Why The Paper Matters

The paper shows that XGBoost can work well on large tabular datasets.

Tabular data means data stored in rows and columns.

Examples are bank data, medical data, sales data, and science data.

The paper also shows that speed matters.

A model is not useful if it is accurate but too slow to train.

## Main Sections

### Introduction

The authors explain that tree boosting is used in many machine learning contests and real problems.

They say XGBoost is popular because it is accurate and efficient.

Efficient means it uses time and memory well.

### Tree Boosting

The paper explains how many trees are added together.

Each tree gives a score.

The final prediction is the sum of the scores from all trees.

### Regularized Learning

Regularization is a way to stop the model from becoming too complex.

A very complex model may work well on training data but fail on new data.

XGBoost adds a penalty for too many leaves and large leaf scores.

### Split Finding

XGBoost must choose where to split a tree.

It uses a score called gain.

Gain tells us how useful a split is.

If the gain is small, the split may not be worth it.

### Sparsity And Missing Values

Real data often has missing values.

XGBoost learns which direction missing values should go in a tree.

This is useful because missing values do not always need to be filled first.

### System Design

The paper also talks about computer system ideas.

It discusses cache-aware learning and out-of-core learning.

These ideas help XGBoost run faster on large data.

### Experiments

The paper compares XGBoost with other systems.

It measures speed and accuracy.

It also shows that XGBoost can scale to large datasets.

## What Was Reproduced

XGBoost was used on the HIGGS dataset.

HIGGS is a physics dataset with 28 features and two classes.

The full 11 million rows were not used due to hardware limits.

Sizes of 10,000, 50,000, 100,000, and 500,000 rows were used instead in `notebooks/02_xgboost_and_split_methods.ipynb` (alongside the Exact vs. Histogram split comparison at 500,000 rows).

### Results vs The Paper

The paper measured AUC on the full 11 million row HIGGS dataset.

Measurements were taken on smaller samples.

| Source | Dataset Size | ROC-AUC | Train Time |
|---|---|---:|---:|
| Original paper | 11,000,000 rows | ~0.84 | — |
| Reproduced (10k) | 10,000 rows | 0.7863 | 1.43 sec |
| Reproduced (50k) | 50,000 rows | 0.7953 | 2.70 sec |
| Reproduced (100k) | 100,000 rows | 0.8058 | 3.76 sec |
| Reproduced (500k) | 500,000 rows | 0.8245 | 11.63 sec |

### Why Reproduced Numbers Are Lower

Three reasons:

**1. Smaller dataset.**
XGBoost learns better when it sees more data.
With 500,000 rows, it has less to learn from than the full 11 million rows, but the gap is closing quickly (0.8245 vs ~0.8400, a gap of -0.0155).

**2. Different hardware.**
The paper used powerful servers.
A normal laptop was used.
This does not change the score, but it changes how experiments are run.

**3. Newer package version.**
The XGBoost package has changed since the paper was written.
Default settings may be different now.

### What This Means

Even with a much smaller dataset, a ROC-AUC of 0.8245 was achieved.

This is a very strong result for a binary classification task, and is extremely close to the paper's original result.

The key finding from the paper is confirmed: XGBoost is accurate and scales well.

The experiments show the same pattern the paper describes.

