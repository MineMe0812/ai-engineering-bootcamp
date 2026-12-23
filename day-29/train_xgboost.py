
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)


# ============================================================
# 1. Load dataset
# ============================================================

df = pd.read_csv("btc_lightgbm_dataset.csv")

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True,
)

print("=" * 60)
print("XGBOOST BTC PREDICTION")
print("=" * 60)

print("Total rows:", len(df))


# ============================================================
# 2. Features and configuration
# ============================================================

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

HORIZONS = [5, 15, 30]

PURGE_GAP = 30

train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)


# ============================================================
# 3. Chronological split
# ============================================================

train_df = df.iloc[
    :train_end - PURGE_GAP
].copy()

val_df = df.iloc[
    train_end:val_end - PURGE_GAP
].copy()

print("\nDataset split")
print("-" * 60)

print("Training:", len(train_df))
print("Validation:", len(val_df))

print(
    "Training period:",
    train_df["timestamp"].iloc[0],
    "to",
    train_df["timestamp"].iloc[-1],
)

print(
    "Validation period:",
    val_df["timestamp"].iloc[0],
    "to",
    val_df["timestamp"].iloc[-1],
)


# ============================================================
# 4. Train independent XGBoost models
# ============================================================

for horizon in HORIZONS:

    print("\n" + "=" * 60)
    print(f"TRAINING XGBOOST — {horizon}m")
    print("=" * 60)

    TARGET = f"target_{horizon}m"

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET].astype(int)

    X_val = val_df[FEATURES]
    y_val = val_df[TARGET].astype(int)

    # --------------------------------------------------------
    # Model configuration
    # --------------------------------------------------------

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",

        n_estimators=500,
        learning_rate=0.03,

        max_depth=4,
        min_child_weight=100,

        subsample=0.8,
        colsample_bytree=0.9,

        reg_alpha=0.1,
        reg_lambda=1.0,

        tree_method="hist",

        early_stopping_rounds=30,

        random_state=42,
        n_jobs=-1,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=25,
    )

    # --------------------------------------------------------
    # Validation predictions
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y_val,
        predictions,
    )

    auc = roc_auc_score(
        y_val,
        probabilities,
    )

    brier = brier_score_loss(
        y_val,
        probabilities,
    )

    loss = log_loss(
        y_val,
        probabilities,
        labels=[0, 1],
    )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print(f"\n{horizon}m Validation Results")
    print("-" * 40)

    print(
        "Best iteration:",
        model.best_iteration,
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC AUC:  {auc:.4f}")
    print(f"Brier:    {brier:.4f}")
    print(f"Log Loss: {loss:.4f}")

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    model_path = f"xgboost_{horizon}m.json"

    model.save_model(model_path)

    print("Saved:", model_path)

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_,
    })

    importance = importance.sort_values(
        "importance",
        ascending=False,
    )

    print("\nFeature Importance")
    print(importance.to_string(index=False))


print("\n" + "=" * 60)
print("ALL XGBOOST MODELS TRAINED")
print("=" * 60)
