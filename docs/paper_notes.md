# Study Notes

## Key Words

Boosting:

```text
A method that builds models one by one.
Each new model tries to fix old mistakes.
```

Decision tree:

```text
A model that asks yes-or-no style questions about the data.
```

Gradient:

```text
A number that tells the model how to change to reduce mistakes.
```

Hessian:

```text
A number that gives extra information about how the mistake is changing.
```

Regularization:

```text
A penalty that keeps the model from becoming too complex.
```

ROC-AUC:

```text
A score for binary classification.
It tells how well the model separates class 0 and class 1.
Higher is better.
```

## Main Reproduction Idea

The paper tested XGBoost on large data.

A smaller but practical setup is used here.

The goal is to show the same kind of experiment:

- train XGBoost
- measure model quality
- measure speed
- compare with other models
- explain why results differ

## Findings

XGBoost was run on the HIGGS dataset.

Four sizes were used in `notebooks/02_xgboost_and_split_methods.ipynb`: 10,000, 50,000, 100,000, and 500,000 rows.

Here is what was measured:

| Dataset Size | ROC-AUC | Accuracy | Training Time | Peak ΔRAM |
|---|---:|---:|---:|---:|
| 10,000 rows | 0.7863 | 0.7115 | 1.43 seconds | 36.8 MB |
| 50,000 rows | 0.7953 | 0.7180 | 2.70 seconds | 53.7 MB |
| 100,000 rows | 0.8058 | 0.7272 | 3.76 seconds | 52.0 MB |
| 500,000 rows | 0.8245 | 0.7441 | 11.63 seconds | 93.6 MB |

The original paper reported around 0.84 ROC-AUC on the full HIGGS dataset (11 million rows).

The highest number achieved (0.8245) is very close to this (0.0155 below ~0.84).

Only 500,000 rows were used (less than 5% of the full dataset), yet nearly the same accuracy was achieved.

The key idea is still the same: XGBoost learns well, and it gets better as it sees more data.

