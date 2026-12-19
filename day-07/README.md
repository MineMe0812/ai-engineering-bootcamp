# Day 07 --- Advanced Machine Learning

## Learning objectives

Compare classification algorithms and evaluate model stability.

## Lessons covered

1.  Decision Trees.
2.  Random Forests.
3.  Comparing models.
4.  Cross-validation.
5.  Confusion matrices and feature importance.
6.  Mini-project: Crypto Market Model Comparison.

## Practical experiments

Compared Logistic Regression, Decision Tree and Random Forest on the
synthetic crypto market dataset.

Recorded experiments included: - Logistic Regression accuracy around
92%. - Decision Tree accuracy around 93.5%. - Random Forest accuracy up
to around 96% on one test split. - Random Forest cross-validation
average around 94.7% in the recorded comparison.

Also inspected feature importance and plotted a confusion matrix, saving
the plot to an image because the WSL Matplotlib backend was
non-interactive.

## Important concepts

-   A Decision Tree learns a sequence of feature-based splits.
-   A Random Forest combines multiple decision trees.
-   A single split can give a misleading impression of model quality.
-   Cross-validation evaluates a model across multiple folds.
-   Feature importance is a model-specific indication of which inputs
    contributed to predictions; it is not proof of causation.
-   In WSL environments using a non-interactive Matplotlib backend,
    `plt.savefig()` is useful when `plt.show()` cannot open a window.

## What I can do now

I can train and compare several classifiers, use cross-validation,
inspect confusion matrices and interpret feature importance cautiously.
