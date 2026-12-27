# XGBoost Algorithm

## What Is XGBoost?

XGBoost is a machine learning method.

It is mostly used for tabular data.

Tabular data means rows and columns.

XGBoost builds many small decision trees.

Each new tree tries to fix mistakes made by the old trees.

## Gradient Boosting

Gradient boosting means building models one after another.

The next model learns from the mistakes of the current model.

This is different from Random Forest.

Random Forest builds many trees separately.

XGBoost builds trees in order.

## Residual Learning

A residual is a mistake.

Example:

```text
Real answer = 10
Model prediction = 7
Mistake = 3
```

Boosting uses this idea.

The next tree tries to reduce the mistake.

## Objective Function

The objective function is what the model wants to make better.

For XGBoost, it has two goals:

```text
1. Make good predictions.
2. Keep the model simple.
```

## Taylor Expansion

Taylor expansion is a math tool.

XGBoost uses it to estimate how useful a new tree will be.

It uses two values:

- gradient
- Hessian

Gradient tells the model which way to move.

Hessian gives extra information about the mistake.

## Gain Calculation

Gain tells XGBoost if a split is useful.

If a split has high gain, XGBoost keeps it.

If a split has low gain, XGBoost may stop.

## Regularization

Regularization means adding a penalty.

The penalty stops the tree from becoming too large or too strong.

This helps the model work better on new data.

## Tree Growth

XGBoost grows trees level by level.

This means it expands the tree in a balanced way.

Balanced trees can be more stable.

## Pruning

Pruning means removing weak parts of a tree.

If a split does not help enough, XGBoost removes it.

## Missing Value Handling

XGBoost can handle missing values.

It learns the best direction for missing values in each split.

This is helpful for real datasets.

## Sparsity-Aware Learning

Sparse data has many missing or zero values.

XGBoost is designed to work well with this kind of data.

## Prediction Workflow

```mermaid
flowchart TD
    A["New row of data"] --> B["Send row through tree 1"]
    B --> C["Get score from tree 1"]
    C --> D["Send row through tree 2"]
    D --> E["Get score from tree 2"]
    E --> F["Repeat for all trees"]
    F --> G["Add all tree scores"]
    G --> H["Final prediction"]
```

## Training Workflow

```mermaid
flowchart TD
    A["Start with simple prediction"] --> B["Find current mistakes"]
    B --> C["Compute gradient and Hessian"]
    C --> D["Build a new tree"]
    D --> E["Choose splits using gain"]
    E --> F["Add tree to model"]
    F --> G{"More trees needed?"}
    G -->|Yes| B
    G -->|No| H["Final model"]
```

## Pseudocode

```text
Start with a simple prediction.

For each boosting round:
    Find the mistakes.
    Compute gradient and Hessian.
    Build a new tree.
    Choose splits using gain.
    Add the tree to the model.

Return all trees together as the final model.
```

## Worked Example

This example uses very small numbers to show how one boosting step works.

### Setup

Suppose there are three data points.

| Row | Feature (x) | Real Answer (y) |
|---|---|---|
| 1 | 2 | 5 |
| 2 | 4 | 9 |
| 3 | 6 | 7 |

### Step 1 — Start with a simple prediction

XGBoost starts by predicting the average answer for everyone.

```text
Average = (5 + 9 + 7) / 3 = 7
```

So the starting prediction for all rows is 7.

### Step 2 — Find the mistakes (residuals)

A residual is the difference between the real answer and the prediction.

| Row | Real Answer | Prediction | Residual (mistake) |
|---|---|---|---|
| 1 | 5 | 7 | −2 |
| 2 | 9 | 7 | +2 |
| 3 | 7 | 7 | 0 |

### Step 3 — Build a tree to fix the mistakes

XGBoost builds a small tree using the residuals as targets.

The tree learns: "When x is small, predict a lower number. When x is large, predict a higher number."

For this example, the tree might predict:

| Row | Tree Output |
|---|---|
| 1 | −2 |
| 2 | +2 |
| 3 | 0 |

### Step 4 — Update the prediction

The tree output is added to the current prediction.

A learning rate (for example, 0.1) is also used to slow down the update.

This stops the model from changing too fast.

```text
New prediction = old prediction + learning_rate × tree output
New prediction (Row 1) = 7 + 0.1 × (−2) = 6.8
New prediction (Row 2) = 7 + 0.1 × (+2) = 7.2
New prediction (Row 3) = 7 + 0.1 × 0    = 7.0
```

The mistakes are now smaller.

XGBoost repeats this many times, with each tree fixing more of the remaining mistakes.

### Why This Works

Each new tree sees the current mistakes and tries to reduce them.

After many rounds, the total prediction becomes very accurate.

This step-by-step correction is why XGBoost often beats simpler models like a single decision tree.
