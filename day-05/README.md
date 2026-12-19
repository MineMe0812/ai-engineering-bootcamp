# Day 05 --- Machine Learning Fundamentals

## Learning objectives

Understand the basic machine learning workflow and train a first
classification model.

## Lessons covered

1.  What machine learning is.
2.  Supervised, unsupervised and reinforcement learning.
3.  Classification and regression.
4.  Features (`X`) and labels (`y`).
5.  Training and testing datasets.
6.  First Scikit-learn model and evaluation.
7.  Overfitting and underfitting.

## Practical work

Created a small classification example with Scikit-learn and used
`train_test_split()` to separate training and test data. Explored
accuracy, classification reports and confusion matrices.

## Environment lesson

Windows ML package imports were blocked by Windows security policy.
Moved the ML workflow to Ubuntu 22.04 under WSL2, using Python 3.10 and
a shared virtual environment. This was an important practical lesson in
diagnosing environment-specific problems.

## Important concepts

-   Features are model inputs; labels are the target to predict.
-   The training set is used to fit the model; the test set estimates
    performance on unseen data.
-   Accuracy is the fraction of correct predictions.
-   A tiny test set can make accuracy unstable.
-   Overfitting means learning training-specific patterns that do not
    generalize; underfitting means the model has not learned enough
    useful structure.

## What I can do now

I can describe the basic supervised learning workflow, prepare `X` and
`y`, split a dataset and train/evaluate a basic classifier.
