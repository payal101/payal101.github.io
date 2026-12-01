---
layout: post
title: "Regression and Conformal Prediction"
date: 2026-11-30
permalink: /regression-conformal-prediction/
---

Setting:Regression and Conformal Prediction

Suppose you have a predictor trained on a training set,

your data is split into three parts training data 50 percent , 25 percent , 25 percent calibration  and 25 percent test data.

Test data is for evaulation.

You train your predictor  xi,yi on the training data set.

For conformal prediction you use the calibration data set and the predictor is supposed to predict for xn+1 , it has apparently seen all the data points for i.e trained till x1,y1 till xn,yn.

With each prediction having its Residual Ri.

The Ri's are arranged in an ascending order i.e symmetrically rank wise.

So for a coverage of the prediction of xn+1 you are guarnteeing that it your residual error will not do worse than the errors it did before essentially the residual of the kth smallest residual error of the arrangment.

Your prediction interval for this prediciton has coverage radius of kth element which is (1-alpha)(n+1) upperbounded.

The upper bound is required since the rank is supposed to be an integer.

n is the size of the calibration set.

With this setting you have two outcomes.

1.Prediction interval for the predicted point yn+1.

The q quantile /residual thresdhold 

1.You sort the residuals 

2.q^ is one of the observed CALIBRATED residuals whose rank is k =

upp_bound(1-alpha)*(n+1)

3.Which will be in turn used for creating the intervals Cn+1

Later after seeing the true value yn+1 you define the resiudal for Rn+1

$$
R_{n+1}=|Y_{n+1}-\hat f(X_{n+1})|.
$$

So your predictied value will be in the cn+1 interval and therefore 

$$
R(n+1)\leq q^
$$

The new residual will atmost hold kth rank.

$$
P(\text{coverage})
=
\frac{k}{n_2+1},
$$
where
