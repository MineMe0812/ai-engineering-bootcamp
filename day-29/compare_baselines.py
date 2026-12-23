
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

import lightgbm as lgb


# ============================================================
# 1. Load validation data
# ============================================================

df = pd.read_csv("btc_lightgbm_dataset.csv")

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True,
)

train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

PURGE_GAP = 30

val_df = df.iloc[
    train_end:val_end - PURGE_GAP
].copy()

print("Validation rows:", len(val_df))


# ============================================================
# 2. Configuration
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


# ============================================================
# 3. Compare LightGBM with prevalence baseline
# ============================================================

for horizon in horizons:

    print("\n" + "=" * 60)
    print(f"BASELINE COMPARISON — {horizon}m")
    print("=" * 60)

    target = f"target_{horizon}m"

    model_path = f"lightgbm_{horizon}m.txt"

    X_val = val_df[feature_columns]

    y_val = val_df[target].astype(int).to_numpy()

    # --------------------------------------------------------
    # Historical prevalence baseline
    # --------------------------------------------------------

    baseline_probability = y_val.mean()

    baseline_predictions = np.full(
        len(y_val),
        baseline_probability,
    )

    baseline_classes = (
        baseline_predictions >= 0.5
    ).astype(int)

    baseline_accuracy = accuracy_score(
        y_val,
        baseline_classes,
    )

    baseline_brier = brier_score_loss(
        y_val,
        baseline_predictions,
    )

    baseline_logloss = log_loss(
        y_val,
        baseline_predictions,
        labels=[0, 1],
    )

    # --------------------------------------------------------
    # LightGBM model
    # --------------------------------------------------------

    model = lgb.Booster(
        model_file=model_path,
    )

    model_probabilities = model.predict(
        X_val,
        num_iteration=model.best_iteration,
    )

    model_predictions = (
        model_probabilities >= 0.5
    ).astype(int)

    model_accuracy = accuracy_score(
        y_val,
        model_predictions,
    )

    model_auc = roc_auc_score(
        y_val,
        model_probabilities,
    )

    model_brier = brier_score_loss(
        y_val,
        model_probabilities,
    )

    model_logloss = log_loss(
        y_val,
        model_probabilities,
        labels=[0, 1],
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print(f"Validation UP rate: {baseline_probability:.4f}")

    print("\nBaseline")
    print(f"Accuracy: {baseline_accuracy:.4f}")
    print(f"ROC AUC:  0.5000")
    print(f"Brier:    {baseline_brier:.4f}")
    print(f"Log Loss: {baseline_logloss:.4f}")

    print("\nLightGBM")
    print(f"Accuracy: {model_accuracy:.4f}")
    print(f"ROC AUC:  {model_auc:.4f}")
    print(f"Brier:    {model_brier:.4f}")
    print(f"Log Loss: {model_logloss:.4f}")

    print("\nImprovement over baseline")

    print(
        f"Brier improvement: "
        f"{baseline_brier - model_brier:+.6f}"
    )

    print(
        f"Log loss improvement: "
        f"{baseline_logloss - model_logloss:+.6f}"
    )
