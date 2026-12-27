# Mathematical Derivations

This file explains the main math in simple English.

## Prediction

XGBoost adds the output of many trees.

Formula:

```text
y_hat_i = sum_k f_k(x_i)
```

Simple meaning:

```text
The final prediction is made by adding the scores from all trees.
```

## Objective Function

An objective function is the score the model tries to improve.

It has two parts:

```text
Objective = training loss + regularization
```

Formula:

```text
Obj = sum_i l(y_i, y_hat_i) + sum_k Omega(f_k)
```

Simple meaning:

```text
The model wants to make fewer mistakes.
It also wants to stay simple.
```

## Tree Penalty

Formula:

```text
Omega(f) = gamma * T + 1/2 * lambda * sum_j w_j^2
```

Simple meaning:

```text
T is the number of leaves.
w is the score inside a leaf.
gamma gives a cost for adding leaves.
lambda gives a cost for large leaf scores.
```

## Taylor Expansion

XGBoost uses a second-order approximation.

This helps it decide how much a new tree should fix the old mistakes.

Formula:

```text
Obj_t ≈ sum_i [g_i f_t(x_i) + 1/2 h_i f_t(x_i)^2] + Omega(f_t)
```

Simple meaning:

```text
g tells the direction of the mistake.
h gives more detail about the shape of the mistake.
Together they help XGBoost choose better trees.
```

## Best Leaf Weight

Formula:

```text
w_j* = -G_j / (H_j + lambda)
```

Simple meaning:

```text
The best score for a leaf depends on the total gradient and Hessian in that leaf.
lambda makes the score smaller and safer.
```

## Split Gain

Formula:

```text
Gain = 1/2 * [
    G_L^2 / (H_L + lambda)
  + G_R^2 / (H_R + lambda)
  - G^2 / (H + lambda)
] - gamma
```

Simple meaning:

```text
Gain tells us if a split is useful.
If gain is high, the split helps.
If gain is low or negative, the split should not be used.
```

## Small Example

Suppose a leaf has many wrong predictions.

The gradients in that leaf will show that the model needs to change.

XGBoost checks possible splits.

If splitting the leaf makes the two new leaves much better, the gain is high.

Then XGBoost keeps the split.

