# Day 10 --- Deep Learning Improvements

## Learning objectives

Improve training practice with validation data, regularization
experiments, learning-rate tuning and mini-batches.

## Lessons covered

1.  Training, validation and test splits.
2.  Overfitting and underfitting in neural networks.
3.  Dropout and weight decay.
4.  Learning-rate experiments.
5.  Batch training and DataLoader.
6.  Improved PyTorch crypto classifier.

## Practical work

Used a 70/15/15 train/validation/test split. Fit `StandardScaler` on
training features only. Compared dropout and weight decay, tested
several learning rates, and used a DataLoader with mini-batches.

The final binary PyTorch classifier used a 5→64→32→1 network with ReLU
hidden activations and Sigmoid output. Early stopping restored the best
validation checkpoint. The recorded test accuracy was approximately
97.33%, with confusion matrix `[[74, 1], [3, 72]]`.

## Important concepts

-   Validation data helps select models and training settings; test data
    is reserved for final evaluation.
-   Dropout and weight decay are regularization methods, but they do not
    always improve a particular experiment.
-   Batch size controls how many samples contribute to each optimizer
    update.
-   A learning rate that is too small can train slowly; one that is too
    large can make training unstable.
-   Early stopping can prevent continued training after validation
    performance stops improving.
-   High scores on synthetic data should not be interpreted as real
    market forecasting performance.

## What I can do now

I can split data appropriately, use a DataLoader, run controlled
hyperparameter experiments and restore the best validation checkpoint.
