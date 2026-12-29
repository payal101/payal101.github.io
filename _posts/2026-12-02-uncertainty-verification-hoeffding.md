---
published: false
layout: post
title: "Uncertainty Verification with Hoeffding's Inequality"
date: 2026-12-02
permalink: /uncertainty-verification-hoeffding/
category: "Uncertainty verification"
---

## Coverage as a Statistical Guarantee

Suppose a predictive model produces a prediction interval

$$
I(x) = [L(x), U(x)]
$$

for a response $Y$ given $X=x$. For a desired coverage level $1-\alpha$, we want

$$
\Pr(Y \in I(X)) \geq 1-\alpha.
$$

## From Coverage to a Random Variable

Define the coverage indicator

$$
Z_i = \mathbf{1}\{Y_i \in I(X_i)\} =
\begin{cases}
1, & Y_i \in I(X_i),\\
0, & Y_i \notin I(X_i).
\end{cases}
$$

Then

$$
\mathbb{E}[Z_i] = \Pr(Y_i \in I(X_i)) = p,
$$

where

$$
p = \Pr(Y \in I(X))
$$

is the true coverage probability.

Given $n$ observations, define

$$
S_n = \sum_{i=1}^n Z_i.
$$

The empirical coverage is therefore

$$
\hat p = \frac{S_n}{n} = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\{Y_i \in I(X_i)\}.
$$

Since $\mathbb{E}[Z_i]=p$,

$$
\mathbb{E}[\hat p]=p.
$$

## Concentration of Empirical Coverage

We are interested in how close the empirical coverage $\hat p$ is to the true coverage $p$. Assume the evaluation observations are independent draws from the same distribution, and the model and its prediction intervals were fixed before evaluating them. Then the coverage indicators $Z_i$ are independent Bernoulli random variables with common mean $p$.

Define the centered variables

$$
X_i = Z_i-p.
$$

Then

$$
\mathbb{E}[X_i]=0
$$

and

$$
\hat p-p = \frac{1}{n}\sum_{i=1}^n(Z_i-p) = \frac{1}{n}\sum_{i=1}^n X_i.
$$

Since $Z_i \in [0,1]$, Hoeffding's inequality gives

$$
\Pr\left(\left|\hat p-p\right|\geq\epsilon\right) \leq 2\exp(-2n\epsilon^2).
$$

Thus, with probability at least $1-\delta$,

$$
\left|\hat p-p\right| \leq \sqrt{\frac{\log(2/\delta)}{2n}}.
$$

## Validating the Desired Coverage

Since

$$
|\hat p-p|\leq\epsilon
$$

implies

$$
p\geq\hat p-\epsilon,
$$

we obtain, with probability at least $1-\delta$,

$$
p \geq \hat p-\sqrt{\frac{\log(2/\delta)}{2n}}.
$$

Therefore, if

$$
\hat p-\sqrt{\frac{\log(2/\delta)}{2n}} \geq 1-\alpha,
$$

then

$$
\boxed{p\geq1-\alpha}
$$

with confidence at least $1-\delta$. This verifies marginal coverage over the evaluation distribution; it does not guarantee coverage separately for every input value $x$.
