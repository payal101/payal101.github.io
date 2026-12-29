---
published: false
layout: post
title: "Split Conformal Prediction"
date: 2026-12-01
permalink: /split-conformal-prediction/
category: "Conformal prediction"
---

## Setting: Regression and Conformal Prediction

Suppose you have a predictor trained on a training set. Your data is split into three parts: 50 percent training data, 25 percent calibration data, and 25 percent test data.

Test data is for evaluation.
You train your predictor $\hat{f}$ only on the training data set.
For conformal prediction, you use the calibration data set $(X_1, Y_1), \dots, (X_n, Y_n)$ (which the predictor has not seen during training), and the predictor is supposed to predict for a new point $X_{n+1}$.

Each calibration prediction has a residual:

$$
R_i = \left|Y_i - \hat{f}(X_i)\right|.
$$

The $R_i$'s are arranged in ascending order by rank: $R_{(1)} \le R_{(2)} \le \dots \le R_{(n)}$.

So for coverage of the prediction of $X_{n+1}$, you are guaranteeing that your residual error will not do worse than the $k$-th smallest residual error of the arrangement.

Your prediction interval for this prediction has a symmetric radius of the $k$-th element, where $k$ is the ceiling of $(1-\alpha)(n+1)$.

The ceiling is required since the rank is supposed to be an integer, and $n$ is the size of the calibration set.

With this setting, you have two outcomes:

1. The quantile / residual threshold $\hat{q}$:
   - You sort the calibration residuals.
   - $\hat{q}$ is the observed calibrated residual at rank $k = \lceil (1-\alpha)(n+1) \rceil$, or $+\infty$ if $k = n+1$.
2. The prediction interval $C_{n+1} = [\hat{f}(X_{n+1}) - \hat{q},\; \hat{f}(X_{n+1}) + \hat{q}]$ for the target $Y_{n+1}$.

Later, after seeing the true value $Y_{n+1}$, you define the residual $R_{n+1}$:

$$
R_{n+1} = |Y_{n+1} - \hat{f}(X_{n+1})|.
$$

Your true value $Y_{n+1}$ will be in the $C_{n+1}$ interval if and only if $R_{n+1} \le \hat{q}$, meaning the new residual has rank at most $k$ among all $n+1$ residuals. Therefore, assuming exchangeability (and no ties):

$$
\Pr(\text{coverage}) = \Pr(Y_{n+1} \in C_{n+1}) \ge \frac{k}{n+1} \ge 1 - \alpha,
$$

where $n$ is the size of the calibration set.

