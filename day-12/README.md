# Day 12 --- Improving Neural Network Performance

## Learning objectives

Run controlled experiments to understand how learning rate, batch size,
early stopping and architecture affect model performance.

## Lessons covered

1.  Learning-rate tuning.
2.  Batch-size experiments.
3.  Early stopping.
4.  Learning curves.
5.  Model architecture experiments.
6.  Improved crypto trend classifier.

## Practical experiments

-   Tested learning rates from 0.0001 through 0.1. The best observed
    validation accuracy was 85% at learning rate 0.05.
-   Compared batch sizes 16, 32, 64, 128 and 840. Full-batch size 840
    achieved 85% validation accuracy in the recorded run; batch size 16
    was close at 84.44%.
-   Implemented early stopping with patience 15 and restored best
    weights using `copy.deepcopy(model.state_dict())`.
-   Plotted training and validation losses; a decreasing training loss
    alongside increasing validation loss indicated overfitting.
-   Compared architectures:
    -   Model A: 5→64→32→3
    -   Model B: 5→128→64→3
    -   Model C: 5→32→3

The combined experiment selected Model B by validation accuracy (83.89%)
in one comparison, while Model A had the lowest validation loss. These
were close results, so the chosen selection metric matters.

## Important concepts

-   Change one experimental factor at a time when trying to understand
    its effect.
-   Validation loss and validation accuracy measure different aspects of
    performance.
-   Early stopping monitors validation performance and restores the best
    checkpoint; it does not guarantee a lower loss on every run.
-   A larger architecture is not automatically better.
-   Use `copy.deepcopy()` when saving an independent snapshot of a
    model's weights.

## What I can do now

I can compare training configurations, use early stopping, interpret
learning curves and select an architecture using validation metrics.
