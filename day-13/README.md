# Day 13 --- Model Evaluation, Generalization and Optimization

## Learning objectives

Assess whether model performance is trustworthy and whether it is likely
to generalize to unseen data.

## Lessons covered

1.  Generalization.
2.  Data leakage.
3.  Precision, recall and F1-score.
4.  Confusion-matrix analysis.
5.  Robust evaluation and cross-validation.
6.  Mini-project: Reliable Crypto Trend Classifier.

## Practical project

Evaluated the selected three-class classifier on a held-out test set.
The recorded result was: - Test loss: approximately 0.5123. - Test
accuracy: approximately 77.22%. - Weighted precision: approximately
0.7723. - Weighted recall: approximately 0.7722. - Weighted F1:
approximately 0.7712.

Confusion matrix:

``` text
[[41, 10,  9],
 [17, 43,  0],
 [ 4,  1, 55]]
```

SIDEWAYS was the strongest class in this run; distinguishing UP from
DOWN was more difficult.

## Important concepts

-   Generalization means performing well on unseen data.
-   Data leakage occurs when information unavailable at prediction time
    influences training or evaluation.
-   Precision = TP / (TP + FP).
-   Recall = TP / (TP + FN).
-   F1 is the harmonic mean of precision and recall.
-   In a confusion matrix, rows represent actual classes and columns
    represent predicted classes in the convention used in this project.
-   Cross-validation estimates performance across multiple folds; the
    final test set should remain untouched until model selection is
    complete.
-   A large train/test gap may indicate overfitting, distribution
    differences or data issues; investigate rather than assuming a
    single cause.

## What I can do now

I can evaluate multi-class predictions with precision, recall, F1,
confusion matrices and cross-validation, while watching for leakage and
overfitting.
