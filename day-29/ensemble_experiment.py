
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    log_loss,
)


# ============================================================
# 1. Load validation data
# ============================================================

df = pd.read_csv("btc_lightgbm_dataset.csv")

train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

PURGE_GAP = 30

train_df = df.iloc[:train_end - PURGE_GAP]
val_df = df.iloc[train_end:val_end - PURGE_GAP]


FEATURES = [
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


# ============================================================
# 2. Evaluate each horizon
# ============================================================

for horizon in [5, 15, 30]:

    print("\n" + "=" * 60)
    print(f"ENSEMBLE EXPERIMENT — {horizon}m")
    print("=" * 60)

    target = f"target_{horizon}m"

    X_val = val_df[FEATURES]
    y_val = val_df[target].astype(int).to_numpy()

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    lgb_model = lgb.Booster(
        model_file=f"lightgbm_{horizon}m.txt"
    )

    xgb_model = xgb.XGBClassifier()

    xgb_model.load_model(
        f"xgboost_{horizon}m.json"
    )

    # --------------------------------------------------------
    # Predict probabilities
    # --------------------------------------------------------

    lgb_prob = lgb_model.predict(X_val)

    xgb_prob = xgb_model.predict_proba(
        X_val
    )[:, 1]

    ensemble_prob = (
        0.5 * lgb_prob
        + 0.5 * xgb_prob
    )

    baseline_prob = np.full(
        len(y_val),
        train_df[target].mean(),
    )

    # --------------------------------------------------------
    # Compare models
    # --------------------------------------------------------

    predictions = {
        "Baseline": baseline_prob,
        "LightGBM": lgb_prob,
        "XGBoost": xgb_prob,
        "Ensemble": ensemble_prob,
    }

    for name, probabilities in predictions.items():

        print(f"\n{name}")

        auc = (
            0.5
            if name == "Baseline"
            else roc_auc_score(y_val, probabilities)
        )

        print(f"ROC AUC: {auc:.4f}")

        print(
            f"Brier: "
            f"{brier_score_loss(y_val, probabilities):.4f}"
        )

        loss = log_loss(
            y_val,
            probabilities,
            labels=[0, 1],
        )

        print(f"Log Loss: {loss:.4f}")

    # --------------------------------------------------------
    # Model correlation
    # --------------------------------------------------------

    correlation = np.corrcoef(
        lgb_prob,
        xgb_prob,
    )[0, 1]

    print(
        "\nPrediction correlation:",
        round(correlation, 4),
    )

print("\nEnsemble experiment completed.")
