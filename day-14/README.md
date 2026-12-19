# Day 14 --- Model Reliability and Experiment Tracking

## Learning objectives

Make model experiments reproducible, comparable and traceable, and save
the best model checkpoint.

## Lessons covered

1.  Experiment tracking.
2.  Reproducibility and random seeds.
3.  Model comparison and parameter counts.
4.  Hyperparameter optimization and grid search.
5.  Model checkpoints.
6.  Mini-project: reusable experiment tracking system.

## Practical project

Built an experiment runner comparing three model architectures, two
learning rates and two batch sizes: - 3 architectures × 2 learning rates
× 2 batch sizes = 12 experiments. - Learning rates: 0.01 and 0.05. -
Batch sizes: 32 and 840. - Early stopping with patience 15. - Saved
experiment metrics to `experiment_results.csv`. - Saved the winning
weights to `best_model.pth`.

Model parameter counts: - Model A (5→64→32→3): 2,627. - Model B
(5→128→64→3): 9,091. - Model C (5→32→3): 291.

The recorded grid-search winner was Model A with learning rate 0.05 and
batch size 32, at 85% validation accuracy and approximately 0.38238
validation loss. The selection rule prioritized validation accuracy,
then lower validation loss.

## Important concepts

-   A reproducible experiment records model, hyperparameters, data
    split, metrics and random seeds.
-   A seed helps control randomness; it does not make a model more
    accurate.
-   Hyperparameters are chosen before/during training; model parameters
    (weights and biases) are learned.
-   Grid search tests a defined set of combinations.
-   A `state_dict` stores learned parameters, not the architecture.
-   Recreate the matching architecture before loading a checkpoint.
-   Use a separate, untouched test set for final evaluation.

## What I can do now

I can run and track multiple experiments, select a winner using
validation metrics, save its weights and reload the matching
architecture.
