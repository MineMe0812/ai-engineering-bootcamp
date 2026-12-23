
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    log_loss,
)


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

for horizon in [5, 15, 30]:

    print("\n" + "=" * 60)
    print(f"MODEL COMPARISON — {horizon}m")
    print("=" * 60)

    target = f"target_{horizon}m"

    X_val = val_df[FEATURES]
    y_val = val_df[target].astype(int).to_numpy()

    baseline_probability = (
        train_df[target].mean()
    )

    baseline = np.full(
        len(y_val),
        baseline_probability,
    )

    lgb_model = lgb.Booster(
        model_file=f"lightgbm_{horizon}m.txt"
    )

    xgb_model = xgb.XGBClassifier()

    xgb_model.load_model(
        f"xgboost_{horizon}m.json"
    )

    predictions = {
        "Baseline": baseline,
        "LightGBM": lgb_model.predict(X_val),
        "XGBoost": xgb_model.predict_proba(X_val)[:, 1],
    }

    for name, probabilities in predictions.items():

        print(f"\n{name}")

        print(
            "ROC AUC:",
            round(
                0.5 if name == "Baseline"
                else roc_auc_score(y_val, probabilities),
                4,
            ),
        )

        print(
            "Brier:",
            round(
                brier_score_loss(y_val, probabilities),
                4,
            ),
        )

        print(
            "Log Loss:",
            round(
                log_loss(
                    y_val,
                    probabilities,
                    labels=[0, 1],
                ),
                4,
            ),
        )

    print(
        "\nTraining UP rate:",
        round(baseline_probability, 4),
    )

print("\nComparison complete.")
