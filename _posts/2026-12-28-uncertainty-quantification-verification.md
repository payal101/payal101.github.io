---
layout: post
title: "Why does uncertainty quantification need uncertainty verification?"
date: 2026-12-28
permalink: /uncertainty-quantification-verification/
category: "Uncertainty quantification"
---

Uncertainty quantification can use Bayesian thinking to represent both epistemic and aleatoric uncertainty.

Epistemic uncertainty comes from limited knowledge about the model or its parameters. More informative data can reduce it. Aleatoric uncertainty is the randomness remaining in an outcome given the information available.

The Bayesian framework can give a predictive interval for each input. How do we verify that the interval covers the true outcome often enough on fresh data?

Consider the post-mortem salmon fMRI experiment by Bennett and colleagues. An analysis without correction for multiple comparisons found apparently active voxels in a dead salmon's brain. The result disappeared after correction. It is an example of why statistical inference needs a way to control false positives. [Bennett et al.](https://www.sciencedirect.com/science/article/abs/pii/S1053811909712029)

If similar mistakes occur in medical AI, the consequences can be serious.

## Prediction intervals and confidence intervals

A confidence interval describes uncertainty about a population parameter. A prediction interval describes a range for a future outcome. Bayesian credible intervals describe posterior uncertainty about a parameter, and Bayesian predictive intervals describe uncertainty about a future observation.

Frequentist methods can also construct confidence and prediction intervals under appropriate assumptions. A Bayesian predictive interval depends on the prior and likelihood. Neither approach automatically guarantees coverage when its assumptions fail.

Confidence sequences give intervals that cover a fixed parameter simultaneously over time with a specified probability. They need not be nested. Related work on post-selection inference studies how selection affects confidence intervals. [Xu, Wang and Ramdas (2024)](https://doi.org/10.1214/24-ejs2253)

Controlling the size of prediction sets is also important. A set containing every possible outcome has perfect coverage but may be useless.

## Verifying coverage

During my internship at TIFR Mumbai, we constructed a testing approach for prediction intervals. Here is the idea.

Let the model give an interval for an input $$x$$.

$$
I(x) = [L(x), U(x)].
$$

Fix the interval rule before testing. Suppose the test set contains $$n$$ independent, identically distributed pairs $$(X_i,Y_i)$$ from the population of interest, held out from model training and interval selection.

Define the true coverage probability and the indicator of coverage as

$$
p = \Pr\{Y \in I(X)\}, \qquad Z_i = \mathbf{1}\{Y_i \in I(X_i)\}.
$$

Each $$Z_i$$ is Bernoulli with mean $$p$$. The empirical coverage is

$$
\hat p = \frac{1}{n}\sum_{i=1}^{n} Z_i, \qquad \mathbb{E}[\hat p] = p.
$$

If the allowed miss rate is $$\alpha = 0.1$$, the target is

$$
p \geq 1-\alpha = 0.9.
$$

This is coverage averaged over new examples from the population. It does not guarantee 90% coverage at every individual input.

## The Hoeffding bound

The two-sided Hoeffding inequality gives

$$
\Pr\left(|\hat p-p| \geq \varepsilon\right)
\leq 2\exp(-2n\varepsilon^2).
$$

Choose a confidence error level $$\delta \in (0,1)$$ and set

$$
\varepsilon = \sqrt{\frac{\log(2/\delta)}{2n}}.
$$

Then

$$
\Pr\left(|\hat p-p| \leq \varepsilon\right) \geq 1-\delta.
$$

For example, $$\delta=0.05$$ gives a confidence level of at least 95% over repeated independent test samples. The bound is conservative and can be wider than other valid bounds.

A lower confidence bound for $$p$$ is

$$
p_{\mathrm{lower}} = \max\{0,\hat p-\varepsilon\}.
$$

The testing rule certifies the target coverage when

$$
\hat p-\varepsilon \geq 1-\alpha.
$$

If the rule does not pass, the test has not established the target coverage. If it passes, the probability of falsely certifying a fixed rule whose true coverage is below the target is at most $$\delta$$, over repeated test samples.

For example, with $$n=1000$$, $$\delta=0.05$$, and $$\hat p=0.95$$, we get $$\varepsilon \approx 0.043$$ and a lower bound of approximately $$0.907$$. This passes a target of $$0.9$$.

Here $$\alpha$$ is the allowed miss rate, $$\delta$$ controls the probability of an erroneous confidence statement, and $$\varepsilon$$ is the bound on the estimation error.

If we use the same test data to choose among many interval rules, the single-rule guarantee no longer applies directly. We can use a fresh test set or a valid simultaneous correction. Distribution shift can also invalidate the guarantee.

## Risk control and conformal prediction

[Risk-controlling prediction sets](https://arxiv.org/abs/2101.02703) use held-out data to control expected loss at a chosen level under stated assumptions. [Learn then Test](https://arxiv.org/abs/2110.01052) treats calibration as a multiple-testing problem.

Conformal prediction can construct prediction sets with marginal coverage under exchangeability. Its usual guarantee averages over calibration data and a new example. It does not generally promise coverage conditional on every input or the same high-confidence statement about a fixed rule's true coverage used above.

The more independent test samples we have, the smaller $$\varepsilon$$ becomes. That makes our estimate of coverage more precise. It does not by itself make the model's predictions better.
