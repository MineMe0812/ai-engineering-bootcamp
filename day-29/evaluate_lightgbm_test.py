
import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)


# ============================================================
# 1. Load dataset and reproduce chronological split
# ============================================================

df = pd.read_csv("btc_lightgbm_dataset.csv")

train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

PURGE_GAP = 30

train_df = df.iloc[:train_end - PURGE_GAP].copy()

test_df = df.iloc[val_end:].copy()

print("=" * 60)
print("LIGHTGBM FINAL TEST EVALUATION")
print("=" * 60)

print("Training rows:", len(train_df))
print("Test rows:", len(test_df))

print(
    "Training period:",
    train_df["timestamp"].iloc[0],
    "to",
    train_df["timestamp"].iloc[-1],
)

print(
    "Test period:",
    test_df["timestamp"].iloc[0],
    "to",
    test_df["timestamp"].iloc[-1],
)


# ============================================================
# 2. Features and horizons
# ============================================================

feature_columns = [
    "return_1m",
    "return_5m",
    "return_15m",
    "return_60m",
    "volatility_15m",
    "volatility_60m",
    "volume_ratio",
    "high_low_range",
    "close_position",
]

horizons = [5, 15, 30]

X_test = test_df[feature_columns]


# ============================================================
# 3. Evaluate each horizon
# ============================================================

for horizon in horizons:

    print("\n" + "=" * 60)
    print(f"FINAL TEST — {horizon} MINUTES")
    print("=" * 60)

    target = f"target_{horizon}m"

    y_train = train_df[target].astype(int).to_numpy()

    y_test = test_df[target].astype(int).to_numpy()

    # --------------------------------------------------------
    # Baseline: training UP probability
    # --------------------------------------------------------

    baseline_probability = y_train.mean()

    baseline_probabilities = np.full(
        len(y_test),
        baseline_probability,
    )

    baseline_predictions = (
        baseline_probabilities >= 0.5
    ).astype(int)

    # --------------------------------------------------------
    # Load trained LightGBM model
    # --------------------------------------------------------

    model_path = f"lightgbm_{horizon}m.txt"

    model = lgb.Booster(
        model_file=model_path,
    )

    probabilities = model.predict(X_test)

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    print("\nTest UP rate:", round(y_test.mean(), 4))

    print(
        "Training baseline UP probability:",
        round(baseline_probability, 4),
    )

    print("\nBASELINE")

    print(
        "Accuracy:",
        round(accuracy_score(y_test, baseline_predictions), 4),
    )

    print(
        "Brier:",
        round(brier_score_loss(y_test, baseline_probabilities), 4),
    )

    print(
        "Log Loss:",
        round(
            log_loss(
                y_test,
                baseline_probabilities,
                labels=[0, 1],
            ),
            4,
        ),
    )

    print("\nLIGHTGBM")

    print(
        "Accuracy:",
        round(accuracy_score(y_test, predictions), 4),
    )

    print(
        "ROC AUC:",
        round(roc_auc_score(y_test, probabilities), 4),
    )

    print(
        "Brier:",
        round(brier_score_loss(y_test, probabilities), 4),
    )

    print(
        "Log Loss:",
        round(
            log_loss(
                y_test,
                probabilities,
                labels=[0, 1],
            ),
            4,
        ),
    )

    print("\nProbability distribution")

    print("Mean:", round(probabilities.mean(), 4))
    print("Std:", round(probabilities.std(), 4))
    print("Min:", round(probabilities.min(), 4))
    print("Max:", round(probabilities.max(), 4))
