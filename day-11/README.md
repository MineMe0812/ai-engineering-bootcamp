# Day 11 --- Advanced Neural Networks: Multi-Class Classification

## Learning objectives

Move from binary classification to predicting one of three market-trend
classes.

## Lessons covered

1.  Binary versus multi-class classification.
2.  Softmax.
3.  Cross-Entropy Loss.
4.  Building a multi-class PyTorch classifier.
5.  Evaluating multi-class models.
6.  Mini-project: Crypto Market Trend Classifier.

## Practical project

Created a synthetic dataset with 1,200 rows and three labels: UP, DOWN
and SIDEWAYS. Encoded labels as integer class IDs: - UP = 0 - DOWN = 1 -
SIDEWAYS = 2

Used five features, a 70/15/15 split, training-only StandardScaler
fitting and a network with architecture 5→64→32→3. The final recorded
test accuracy was approximately 75%.

## Important concepts

-   A multi-class output layer has one logit per class.
-   Softmax converts logits into a probability distribution.
-   `CrossEntropyLoss` expects raw logits and integer class-index
    targets (`torch.long`); do not add a Softmax layer before this loss.
-   For binary classification with one Sigmoid output, the single
    probability can represent one class while the other class has
    probability `1 - p`.
-   The highest predicted class probability determines the predicted
    class.

## What I can do now

I can prepare multi-class labels, build a network with one output per
class, train with CrossEntropyLoss and evaluate a three-class
classifier.
