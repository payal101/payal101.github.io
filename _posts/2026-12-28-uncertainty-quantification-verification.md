---
layout: post
title: "Why does uncertainty quantification need uncertainty verification?"
date: 2026-12-28
permalink: /uncertainty-quantification-verification/
category: "Uncertainty quantification"
---

## Uncertainty quantification

Uncertainty quantification is primarily based on Bayesian thinking, which tangibly represents both the epistemic and aleatoric uncertainty.

Epistemic uncertainty is when you lack data and your model mis-reads or provides “wrong” readings due to less data which can be controlled over.

While aleatoric uncertainty you do not have control over, very analogous to laws of nature.

Bayesian framework is useful to give every point prediction the model spits out with a given range. which you would like to rely on.

This can be given in two ways you allow the model to make mistakes in a particular interval/threshold or the model gives its most likely predictions in descending order of elements in a set, which is what [conformal prediction](https://arxiv.org/abs/2107.07511) does.

Despite all of this,you need reliable guarantees.

Consider this 2009 [Bennett, Baird, Miller and Wolford (2009)](https://prefrontal.org/files/posters/Bennett-Salmon-2009.pdf) salmon experiments.Where fmri’s were used in the experiment on the fish’s brain.

It reported that the brain had active regions, though the fish was unalive.

This is an example of why statistical inference needs a “bar” to make mistakes.

If only such mistakes are reported in hospitals or medical AI this can be very disturbing.



In most academic institutions or most of undergraduate courses do not introduce bayesian thinking enough , I think the major reason is that it is too abstract

While the frequentist thinking is useful due its simplified nature of creating confidence intervals using Z-tests , T-Tests or even the Chi-Squared Tests

Such plug in models do not give or quantify the noise you would like to see.

Speaking of confidence intervals I learnt even stronger demands or concepts such as [confidence sequences](https://doi.org/10.1214/20-AOS1991). Related work on post-selection inference — Xu, Z., Wang, R., & Ramdas, A. (2024). Post-selection inference for e-value based confidence intervals. Electronic Journal of Statistics, 18. [https://doi.org/10.1214/24-ejs2253](https://doi.org/10.1214/24-ejs2253) .You would like your model to be so good that it gives out a stream of confidence intervals in a descending manner and you want your true value to be present in each of them. 

Controlling the size of such confidence intervals is also equally important.

You would not want your set size to be the Universe (U) just to report the model to be correct.

Hence for me it was quite hard for me to digest bayesian thinking.  

Why UQ needs verification.





## Building the verification machine


Upper bounds are a useful tool to control this.[Chernoff-Hoeffding Bounds](https://doi.org/10.1080/01621459.1963.10500830) are a classical example of concentration inequalities which give tight upper bounds to the prediction.

$$
\Pr(|\hat p-p|\geq\varepsilon)\leq 2\exp(-2n\varepsilon^2)
$$




- **$$1-\delta$$** — Confidence level of your testing machine.
- **$$1-\alpha$$** — Desired coverage of your model’s prediction intervals.
- **$$\varepsilon$$** — Upper bound on the difference between empirical and true coverage, with confidence $$1-\delta$$.
- **$$p$$** — True probability that the prediction interval contains the actual value.
- **$$\hat p$$** — Empirical probability of coverage, calculated from test samples.

The key equation is


$$
\Pr(|\hat p-p|\leq\varepsilon)\geq 1-\delta
$$


During my internship at TIFR Mumbai we constructed this machine / algorithm

Your model gives a  predictive interval for your input $$x$$.


$$
I(x)=[L(x),U(x)], \qquad p=\Pr(Y\in I(X))\geq 1-\alpha.
$$

 
Our $$p$$ is unknown hence we use $$\alpha$$ as the replacement.

Hence your model should have the correct confidence interval i.e holding the true value 90 percent of the time.

Let’s suppose you play a game, if you answer correctly then you have +1  and 0 if wrong.

This is our indicator function.


$$
Z_i=\mathbf{1}\{Y_i\in I(X_i)\}
$$

(1 if $$Y_i\in I(X_i)$$, 0 if $$Y_i\notin I(X_i)$$)


The empirical probability of coverage is   $$\hat p$$.

This system is Bernoulli in nature. Therefore,the true expectation of  $$\hat p$$ is $$p$$ itself.


$$
\hat p=\frac{1}{n}\sum_{i=1}^{n}Z_i,\qquad \mathbb{E}[\hat p]=p.
$$


The probability that the absolute difference between $$\hat p$$ and $$p$$ can is bounded by the chernoff bound

$$
\hat p-\sqrt{\frac{\log(2/\delta)}{2n}}\geq 1-\alpha
$$

Note:

Since $$p$$ is unknown to us we rely, on $$1-\alpha$$ as the upper bound which is the lower bound of $$p$$.

$$1-\delta$$ is the confidence parameter set on your testing machine.That is how right our testing machine is actually correct.  It is giving us the guarantee over the fact that our true value $$p$$ will be greater than equal to $$1-\alpha$$.




$$
\Pr\left(p\geq \hat p-\varepsilon\right)\geq 1-\delta \quad \text{for the confidence bound}; \qquad p\geq 1-\alpha \text{ is the target}.
$$


$$\delta$$ is the tester’s choice to decide on how reliable your model is i.e it did not just get lucky by reporting a high value of $$\hat p$$.

Here , it means that with $$\delta=0.05$$ i.e 95 percent confidence the difference between your empirical probability and true value should not exceed by the hoeffding  term.

That is one can be 95 percent sure the our estimate wont cross the true value by a certain value.


$$
\Pr\left(|\hat p-p|\leq\sqrt{\frac{\log(2/\delta)}{2n}}\right)\geq 1-\delta.
$$




Since $$p$$ is unknown we use its lower bound in place of it. Which acts as an upper bound for $$\hat p$$.


$$
p\geq \hat p-\sqrt{\frac{\log(2/\delta)}{2n}}\geq 1-\alpha \quad \text{(when the test passes, with confidence }1-\delta\text{)}.
$$


$$\alpha$$ is the allowed miss-rate for your  model to give wrong prediction sets. and $$\varepsilon$$ controls the gap  between your empirical and true value.

Epsilon is the Hoeffding bound.


$$
\varepsilon=\sqrt{\frac{\log(2/\delta)}{2n}}.
$$


This testing machine checks whether $$\hat p-\varepsilon\geq 1-\alpha$$. If $$\hat p-\varepsilon<1-\alpha$$, your model may have just gotten lucky on the test sample. If $$\hat p-\varepsilon\geq 1-\alpha$$, then with confidence at least $$1-\delta$$, you can conclude that the true coverage satisfies $$p\geq 1-\alpha$$. 

$$p$$ is the true achieved probability by $$p$$ of every model, it can be different for every algorithm.I am using the words  algorithm and model exchangeably. 




## There is no scam

When I first got introduced to this model , I got extremely confused sensing something fishy.This term

$$
\varepsilon=\sqrt{\frac{\log(2/\delta)}{2n}}.
$$


The more you increase the number of samples the smaller the value of $$\varepsilon$$ and hence closer you are to $$p$$.

Which makes sense, since machine learning is under the philosophy on how models learn better as they learn more and more number of samples.

$$\hat p$$ can get lucky if the number of samples are very less.For example if the empirical value for 20 patients is 0.95
You test on whether these predictions are reliable.

Now , you construct epsilon
$$
\varepsilon=\sqrt{\frac{\log(2/0.05)}{2(20)}}=\sqrt{\frac{\log(40)}{40}}\approx 0.304
$$

Use the testing machine $$\hat p-\varepsilon=$$
$$
\hat p-\varepsilon=0.95-0.304=0.646
$$
Which is very less than our desired confidence score of $$1-\alpha$$ 
$$
0.646<0.90.
$$
