---
layout: post
title: "Bayesian Linear Regression"
date: 2026-11-28
permalink: /bayesian-linear-regression/
---


You want to build a machine learning model to predict house prices.
Train a model on house prices from 1980–2020 for 1,500 sqft houses and ask it to predict the price of a 5,000 sqft house.
Fit an ordinary least squares model, and it underestimates the real value of the house.


We want our predictions to quantify the epistemic uncertainty when training data is sparse and aleatoric uncertainty.
To make predictions that reflect what a model actually knows, we have to separate two distinct sources of uncertainty:

- **Epistemic uncertainty** is uncertainty about the model and its parameters due to a lack of knowledge—such as sparse training data, unobserved regions of the input space, or uncertainty over the true functional form. Because it stems from missing information, epistemic uncertainty is *reducible*: collecting more observations in sparse regions shrinks it.
- **Aleatoric uncertainty** is inherent randomness in the data-generating process. Think of rolling a die: even if classical mechanics governs the trajectory in principle, unmeasured micro-variations in the throw act as irreducible observation noise. Collecting thousands of rolls characterizes the distribution, but never lets you predict the outcome of the next roll.
With a Gaussian likelihood $p(\mathbf{t}\mid\mathbf{w}) = \mathcal{N}(\mathbf{t}; \Phi\mathbf{w}, \beta^{-1}I)$ (where $\beta = 1/\sigma^2$ is noise precision) and a zero-mean isotropic Gaussian prior $p(\mathbf{w}) = \mathcal{N}(\mathbf{w}; \mathbf{0}, \alpha^{-1}I)$ (where $\alpha$ is prior precision), Bayes' rule gives a Gaussian posterior $p(\mathbf{w}\mid\mathbf{t}) = \mathcal{N}(\mathbf{w}; \mathbf{m}_N, S_N)$:

$$S_N^{-1} = \alpha I + \beta\Phi^\top\Phi, \qquad \mathbf{m}_N = \beta S_N \Phi^\top \mathbf{t}$$

Marginalizing over all plausible weights $\mathbf{w}$ at a test input $\mathbf{x}_*$ separates the predictive variance into aleatoric and epistemic components:

$$p(t_* \mid \mathbf{x}_*, \mathbf{t}) = \mathcal{N}\left(t_*; \; \mathbf{m}_N^\top\boldsymbol{\phi}(\mathbf{x}_*), \; \underbrace{\beta^{-1}}_{\text{aleatoric}} + \underbrace{\boldsymbol{\phi}(\mathbf{x}_*)^\top S_N \boldsymbol{\phi}(\mathbf{x}_*)}_{\text{epistemic}}\right)$$

<details>
<summary><strong>Click to expand derivation</strong></summary>

#### Derivation of the Posterior Distribution

$$t_n = \mathbf{w}^{\top}\boldsymbol{\phi}(\mathbf{x}_n) + \epsilon_n, \qquad \epsilon_n \sim \mathcal{N}(0, \beta^{-1})$$

Therefore,

$$t_n \mid \mathbf{w} \sim \mathcal{N} \left( \mathbf{w}^{\top}\boldsymbol{\phi}(\mathbf{x}_n), \beta^{-1} \right).$$

For $N$ observations $\mathcal{D} = \left\{ (\mathbf{x}_n, t_n) \right\}_{n=1}^{N}$, assuming the observations are conditionally independent:

$$\begin{aligned} p(\mathbf{t}\mid\mathbf{w}) &= \prod_{n=1}^{N} p(t_n\mid\mathbf{w}) \\ &= \prod_{n=1}^{N} \mathcal{N} \left( t_n; \mathbf{w}^{\top}\boldsymbol{\phi}(\mathbf{x}_n), \beta^{-1} \right). \end{aligned}$$

Using $\mathcal{N}(t; \mu, \beta^{-1}) = \left(\frac{\beta}{2\pi}\right)^{1/2} \exp \left[ -\frac{\beta}{2}(t-\mu)^2 \right]$, we get:

$$\begin{aligned} p(\mathbf{t}\mid\mathbf{w}) &= \prod_{n=1}^{N} \left(\frac{\beta}{2\pi}\right)^{1/2} \exp \left[ -\frac{\beta}{2} \left( t_n - \mathbf{w}^{\top}\boldsymbol{\phi}(\mathbf{x}_n) \right)^2 \right] \\ &= \left(\frac{\beta}{2\pi}\right)^{N/2} \exp \left[ -\frac{\beta}{2} \sum_{n=1}^{N} \left( t_n - \mathbf{w}^{\top}\boldsymbol{\phi}(\mathbf{x}_n) \right)^2 \right]. \end{aligned}$$

Define the target vector $\mathbf{t}$ and design matrix $\Phi$:

$$\mathbf{t} = \begin{bmatrix} t_1 \\ t_2 \\ \vdots \\ t_N \end{bmatrix}, \qquad \Phi = \begin{bmatrix} \boldsymbol{\phi}(\mathbf{x}_1)^{\top} \\ \boldsymbol{\phi}(\mathbf{x}_2)^{\top} \\ \vdots \\ \boldsymbol{\phi}(\mathbf{x}_N)^{\top} \end{bmatrix} \implies \Phi\mathbf{w} = \begin{bmatrix} \mathbf{w}^{\top}\boldsymbol{\phi}(\mathbf{x}_1) \\ \mathbf{w}^{\top}\boldsymbol{\phi}(\mathbf{x}_2) \\ \vdots \\ \mathbf{w}^{\top}\boldsymbol{\phi}(\mathbf{x}_N) \end{bmatrix}.$$

Hence, $\sum_{n=1}^{N} \left( t_n - \mathbf{w}^{\top}\boldsymbol{\phi}(\mathbf{x}_n) \right)^2 = (\mathbf{t} - \Phi\mathbf{w})^{\top} (\mathbf{t} - \Phi\mathbf{w})$, giving:

$$\boxed{ p(\mathbf{t}\mid\mathbf{w}) = \left(\frac{\beta}{2\pi}\right)^{N/2} \exp \left[ -\frac{\beta}{2} (\mathbf{t} - \Phi\mathbf{w})^{\top} (\mathbf{t} - \Phi\mathbf{w}) \right] = \mathcal{N} \left( \mathbf{t}; \Phi\mathbf{w}, \beta^{-1}I \right) }$$

with $\mathbb{E}[\mathbf{t}\mid\mathbf{w}] = \Phi\mathbf{w}$ and $\operatorname{Cov}[\mathbf{t}\mid\mathbf{w}] = \beta^{-1}I$.

Now assume the prior $p(\mathbf{w}) = \mathcal{N} (\mathbf{w}; \mathbf{m}_0, S_0)$. By Bayes' rule ($p(\mathbf{w}\mid\mathbf{t}) \propto p(\mathbf{t}\mid\mathbf{w})p(\mathbf{w})$):

$$\begin{aligned} p(\mathbf{w}\mid\mathbf{t}) &\propto \exp \left[ -\frac{\beta}{2} (\mathbf{t} - \Phi\mathbf{w})^{\top} (\mathbf{t} - \Phi\mathbf{w}) \right] \\ &\qquad\times \exp \left[ -\frac{1}{2} (\mathbf{w} - \mathbf{m}_0)^{\top} S_0^{-1} (\mathbf{w} - \mathbf{m}_0) \right]. \end{aligned}$$

Expanding the terms involving $\mathbf{w}$:

$$\begin{aligned} p(\mathbf{w}\mid\mathbf{t}) \propto \exp\left[ -\frac{1}{2} \left\{ \mathbf{w}^{\top} \left( S_0^{-1} + \beta\Phi^{\top}\Phi \right) \mathbf{w} - 2\mathbf{w}^{\top} \left( S_0^{-1}\mathbf{m}_0 + \beta\Phi^{\top}\mathbf{t} \right) \right\} \right]. \end{aligned}$$

Comparing with $\mathcal{N}(\mathbf{w}; \mathbf{m}_N, S_N) \propto \exp \left[ -\frac{1}{2} \left( \mathbf{w}^{\top}S_N^{-1}\mathbf{w} - 2\mathbf{w}^{\top}S_N^{-1}\mathbf{m}_N \right) \right]$, we obtain:

$$\boxed{ p(\mathbf{w}\mid\mathbf{t}) = \mathcal{N} (\mathbf{w}; \mathbf{m}_N, S_N) }$$

where

$$\boxed{ S_N = \left( S_0^{-1} + \beta\Phi^{\top}\Phi \right)^{-1}, \qquad \mathbf{m}_N = S_N \left( S_0^{-1}\mathbf{m}_0 + \beta\Phi^{\top}\mathbf{t} \right). }$$

Setting $\mathbf{m}_0 = \mathbf{0}$ and $S_0 = \alpha^{-1}I$ gives the isotropic expressions above.

</details>

### [Implementing Bayesian Linear Regression](/assets/code/epistemic_gap_bayesian_linear_regression.ipynb)

Setting $\mathbf{m}_0 = \mathbf{0}$ and $S_0 = \alpha^{-1}I$:
A python notebook implemented, with a deliberate epistemic uncertainty.
What if the model never sees selected data points.How is the guarantee achieved on a fresh test data on which it is not trained?

Bayesian linear regression does well on quantifying this uncertainty when the distribution is known i.e the prior distribution is known. But real world data sets do not have a pre-defined distribution. We would like to create predictive intervals i.e a range of possible outputs when the distribution is not known.

A Python notebook implemented, with a deliberate epistemic uncertainty gap. What if the model never sees selected data points? How is the guarantee achieved on fresh test data on which it is not trained?

Frequentist approaches such as OLS and MLE generally give point estimates, while the Bayesian approach goes a step further by providing a posterior predictive distribution.

Bayesian linear regression does well at quantifying uncertainty under its assumed likelihood and prior distributions. But real-world datasets may not follow these assumptions. We would like to create predictive intervals, i.e. a range of possible outputs, while obtaining statistical guarantees without requiring the underlying data distribution to be fully specified.
```python
def fit_blr(Phi, y, alpha=1.0, beta=None):
    """Fit Gaussian-prior Bayesian linear regression.

    Returns posterior mean weights and covariance. `beta` is the
    observation-noise precision (1 / noise_variance).
    """
    Phi = np.asarray(Phi, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if Phi.ndim != 2 or Phi.shape[0] != y.size:
        raise ValueError('Phi must be 2D with one row per target')
    if alpha <= 0 or beta is None or beta <= 0:
        raise ValueError('alpha and beta must be positive')

    precision = alpha * np.eye(Phi.shape[1]) + beta * (Phi.T @ Phi)
    rhs = beta * (Phi.T @ y)
    mean = np.linalg.solve(precision, rhs)
    covariance = np.linalg.solve(precision, np.eye(Phi.shape[1]))
    return mean, covariance

def predict_blr(Phi_star, mean, covariance, beta):
    """Return predictive mean and standard deviation for new inputs."""
    Phi_star = np.asarray(Phi_star, dtype=float)
    pred_mean = Phi_star @ mean
    # diag(Phi_star @ covariance @ Phi_star.T), computed without forming
    # the full test-by-test covariance matrix. Add observation noise.
    epistemic_var = np.sum((Phi_star @ covariance) * Phi_star, axis=1)
    pred_std = np.sqrt(np.maximum(epistemic_var, 0.0) + 1.0 / beta)
    return pred_mean, pred_std

alpha = 1.0
beta = 1.0 / noise_std**2
posterior_mean, posterior_cov = fit_blr(Phi, y, alpha=alpha, beta=beta)
Phi_grid = polynomial_basis(x_grid, degree=5)
blr_mean, blr_std = predict_blr(Phi_grid, posterior_mean, posterior_cov, beta=beta)
print('Posterior mean weights:', posterior_mean)
```

![Synthetic regression data with a deliberate epistemic gap](/assets/images/epistemic_gap_plot_1.png)
*Figure 1: Noisy observations ($y = \sin(1.4x) + 0.15x + \epsilon$, $\epsilon \sim \mathcal{N}(0, 0.35^2)$) sampled on two disconnected intervals, leaving an unobserved gap around the origin (shaded)[cite: 1].*

![OLS vs BLR 90% predictive band](/assets/images/epistemic_gap_plot_2.png)
*Figure 2: Degree-5 polynomial fit comparing Ordinary Least Squares (left) against Bayesian Linear Regression (right, $\alpha = 1.0$, $\beta = 1/0.35^2$)[cite: 2]. OLS assigns a uniform residual half-width ($0.55$) across the entire domain, whereas the BLR $90\%$ predictive band widens through the unobserved gap and near the boundaries ($x = \pm 3$) where data density drops[cite: 2].*

Frequentist approach have tools such as Z-test and T-Tests which give a constant interval irrespective of the output. While Bayesian Approach gives a conservative i.e inflated prediction sets .
Both ways of thinking run into the problem of underfitting or overfitting.
\[
\bar X \pm z_{1-\alpha/2}\frac{\sigma}{\sqrt n}
\]

\[
\bar X \pm t_{n-1,1-\alpha/2}
\frac{s}{\sqrt n}
\]

Anastasios N. Angelopoulos (alongside Stephen Bates, Jitendra Malik, and Michael I. Jordan) for Learn then Test / Risk-Controlling Prediction Sets (RCPS, Bates et al., JACM 2021) wherein it proposes a system where the summary statistics of a distribution are not known and yet we would like to have a control over the prediction sets .


If a model suited for medical applications produce a set of images where in one of the true or probable images are not included in its output or it skipped the true predicted value, it could be named as risky.


Imagine a world where in the model “malicously” or accidentally hid its output on the query we asked for.
To control this or set a tolerance level “RCPS” or conformal prediction is a step to resolve this.

Such is the case with the work on Distribution-Free Risk Controlling Prediction Sets (RCPS), wherein the goal is to control a specified risk associated with prediction sets, even when the underlying distribution is unknown.

The posterior predictive property of Bayesian Linear Regression gives us a point prediction through its mean, while its variance captures both aleatoric and epistemic uncertainty.

If a model suited for medical applications produces a set of images wherein the true or probable image is not included in its output, it could be considered risky.

Imagine a world wherein the model "maliciously" or accidentally hides its output on the query we asked for.

To control this or set a tolerance level for the risk, RCPS or conformal prediction offers a statistical framework.

Frequentist approaches also provide tools such as Z-tests and t-tests to construct confidence intervals. However, confidence intervals and prediction intervals are different, and their widths need not be constant. Bayesian approaches, meanwhile, construct predictive intervals using the posterior predictive distribution.

Both approaches rely on assumptions, and model misspecification can lead to unreliable uncertainty estimates.

Instead, we want a flexible approach wherein we can control the risk associated with prediction sets on unseen data.

Ordinary least squares can fail to give reliable intervals under distribution shift.

