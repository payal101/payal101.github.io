---
layout: post
title: "Why does uncertainty quantification need uncertainty verification?"
date: 2026-12-28
permalink: /uncertainty-quantification-verification/
category: "Uncertainty quantification"
---

Uncertainty quantification can be based on Bayesian thinking, which tangibly represents both the epistemic and aleatoric uncertainty.

Epistemic uncertainty is when you lack data and your model mis-reads or provides “wrong” readings due to less data which can be controlled over.

While aleatoric uncertainty you do not have control over, very analogous to laws of nature.

Bayesian framework is useful to give every point prediction the model spits out with a given range.

Which you can rely on.

This can be given in two ways. You allow the model a particular miss rate for its intervals, or construct a set of predictions calibrated to a target coverage level, as conformal prediction can do under exchangeability.

Despite all of this,you need reliable guarantees.

. Consider this 2009 Bennett, C. M., Wolford, G. L., & Miller, M. B. (2009) salmon experiments.Where fmri’s were used in the experiment on the fish’s brain.

It reported that the brain had active regions, though the fish was unalive.

This is an example of why statistical inference needs a “bar” to make mistakes.

If only such mistakes are reported in hospitals or medical AI this can be very disturbing.



In most academic institutions or most of undergraduate courses do not introduce bayesian thinking enough , I think the major reason is that it is too abstract

While the frequentist thinking is useful due its simplified nature of creating confidence intervals using Z-tests , T-Tests or even the Chi-Squared Tests

Such plug in models do not give or quantify the noise you would like to see.

Speaking of confidence intervals I learnt even stronger demands or concepts such as confidence sequences  Xu, Z., Wang, R., & Ramdas, A. (2024). Post-selection inference for e-value based confidence intervals. Electronic Journal of Statistics, 18. [https://doi.org/10.1214/24-ejs2253](https://doi.org/10.1214/24-ejs2253) .You would like your model to be so good that it gives out a stream of confidence intervals and you want your true value to be present in all of them with a given confidence level. Confidence sequences do not have to be nested. 

Controlling the size of such confidence intervals is also equally important.

You would not want your set size to be the Universe (U) just to report the model to be correct.

Hence for me it was quite hard for me to digest bayesian thinking.  

For independent Bernoulli observations with mean $$p$$, the Chernoff-Hoeffding bound is

$$
\Pr(|\hat p-p|\geq\varepsilon)\leq 2\exp(-2n\varepsilon^2).
$$ 



Upper bounds are a useful tool to control this.Chernoff-Hoeffding Bounds are a classical example of concentration inequalities which give upper bounds on the probability of a deviation.

During my internship at TIFR Mumbai we constructed this machine / algorithm

Your model gives a  predictive interval for your input x.

$$
I(x)=[L(x),U(x)].
$$

Fix this interval rule before testing. Use a fixed number $n$ of independent, identically distributed test examples from the population of interest, held out from training and interval selection. Choose $0<\delta<1$ before testing. 

Now, this should hold with a given coverage target $$1-\alpha$$. Here $$\alpha=0.1$$.

$$
p=\Pr(Y\in I(X))\geq 1-\alpha=0.9.
$$ 



Hence your model should have a prediction interval holding the true value at least 90 percent of the time across new examples.

Let’s suppose you play a game, if you answer correctly then you have +1  and 0 if wrong.

This is our indicator function.

$$
Z_i=\mathbf{1}\{Y_i\in I(X_i)\}
$$

(1 if $$Y_i\in I(X_i)$$, 0 if $$Y_i\notin I(X_i)$$) 

The empirical probability of coverage is  p ^. 

Each $Z_i$ is Bernoulli with mean $p$. Therefore, the expectation of p hat is p itself.

$$
\hat p=\frac{1}{n}\sum_{i=1}^{n}Z_i,\qquad \mathbb E[\hat p]=p.
$$ 



The probability that the absolute difference between p hat and p exceeds a given value is bounded by the Chernoff-Hoeffding bound.

$$
\Pr(|\hat p-p|\geq\varepsilon)\leq 2e^{-2n\varepsilon^2}.
$$

Set

$$
\varepsilon=\sqrt{\frac{\log(2/\delta)}{2n}}.
$$ 

Note:

Since p is unknown to us we use $$1-\alpha$$ as the target lower bound for $$p$$.

1-delta is the confidence parameter set on your testing machine.That is how right our testing machine is actually correct.  It gives us a way to test whether our true value $$p$$ is greater than or equal to $$1-\alpha$$.



$$
\Pr(|\hat p-p|\leq\varepsilon)\geq 1-\delta.
$$ 

Delta is the tester’s choice to decide on how reliable your model is i.e it did not just get lucky by reporting a high value of p hat.

Here , it means that with delta =0.05 i.e 95 percent confidence the difference between your empirical probability and true value should not exceed by the hoeffding  term.

That is one can be 95 percent sure the our estimate wont cross the true value by a certain value.

$$
\Pr\left(|\hat p-p|\leq\sqrt{\frac{\log(2/\delta)}{2n}}\right)\geq 1-\delta.
$$  

$$
\hat p-\sqrt{\frac{\log(2/\delta)}{2n}}\geq 1-\alpha.
$$

Since p is unknown we use its lower bound in place of it. It acts as a lower confidence bound for $$p$$.

$$
p\geq\hat p-\sqrt{\frac{\log(2/\delta)}{2n}}
$$

with confidence at least $$1-\delta$$. We pass the test if the right-hand side is at least $$1-\alpha$$.

.Alpha is the allowed miss-rate for your  model to give wrong prediction sets. and epsilon controls the gap  between your empirical and true value.

Epsilon is the hoeffindg bound. (sqrt log term)

$$
\varepsilon=\sqrt{\frac{\log(2/\delta)}{2n}}.
$$ 

This testing machine checks whether p̂ − ε ≥ 1 − α. If p̂ − ε < 1 − α, your model may have just gotten lucky on the test sample. If p̂ − ε ≥ 1 − α, then the test certifies $$p\geq 1-\alpha$$. For a fixed rule below the target, the probability of false certification is at most $$\delta$$ over repeated test samples. Testing many rules on the same data needs a correction or a fresh test set. 

$p$ is the true coverage probability of each model. It can be different for every algorithm.I am am using the words  algorithm and model exchangeably. 




There is no scam.When I first got introduced to this model , I got extremely confused sensing something fishy.This term

$$
\varepsilon=\sqrt{\frac{\log(2/\delta)}{2n}}.
$$ 

The more you increase the number of samples the smaller the value of epsilon and hence the more precisely you estimate $$p$$, under the independent sampling assumption.

Which makes sense, since machine learning is under the philosophy on how models learn better as they learn more and more number of samples.


  