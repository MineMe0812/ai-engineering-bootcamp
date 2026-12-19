# Day 06 --- Practical Machine Learning

## Learning objectives

Create a larger dataset, preprocess it, engineer features and train a
practical classifier.

## Lessons covered

1.  Generate and explore a larger dataset.
2.  Clean data and handle missing values/duplicates.
3.  Scale features.
4.  Engineer additional features.
5.  Train and evaluate a classification model.
6.  Mini-project: Crypto Market Direction Predictor.

## Practical project

Generated a synthetic 1,000-row crypto market dataset with UP/DOWN
labels and features including price change, volume change and
volatility. Added engineered features such as price-volume interaction
and absolute price change. Trained a Logistic Regression classifier.

The model achieved approximately 92% accuracy on the synthetic test
split.

## Important concepts

-   Preprocessing should be consistent between training and inference.
-   Feature scaling helps algorithms that are sensitive to feature
    magnitude.
-   Fit preprocessing transformations on training data only, then
    transform validation/test data with the fitted transformer.
-   Feature engineering creates useful input signals from existing
    columns.
-   Synthetic data is useful for learning workflows but does not
    establish real-world market prediction ability.

## What I can do now

I can prepare a structured tabular dataset, engineer features, scale
numeric columns and train a basic market-direction classifier.
