
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)


# ============================================================
# 1. Load datasets
# ============================================================

train_df = pd.read_csv("btc_train.csv")
val_df = pd.read_csv("btc_validation.csv")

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

targets = {
    "5m": "target_5m",
    "15m": "target_15m",
    "30m": "target_30m",
}

X_train = train_df[feature_columns]
X_val = val_df[feature_columns]


# ============================================================
# 2. LightGBM configuration
# ============================================================

params = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",

    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": -1,

    "min_child_samples": 100,

    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,

    "lambda_l1": 0.1,
    "lambda_l2": 1.0,

    "verbosity": -1,
    "seed": 42,
    "num_threads": -1,
}


# ============================================================
# 3. Train each horizon
# ============================================================

models = {}

for horizon, target_column in targets.items():

    print("\n" + "=" * 60)
    print(f"Training LightGBM — {horizon}")
    print("=" * 60)

    y_train = train_df[target_column]
    y_val = val_df[target_column]

    train_data = lgb.Dataset(
        X_train,
        label=y_train,
        feature_name=feature_columns,
    )

    val_data = lgb.Dataset(
        X_val,
        label=y_val,
        reference=train_data,
    )

    model = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[val_data],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=30,
                verbose=True,
            ),
            lgb.log_evaluation(
                period=25,
            ),
        ],
    )

    models[horizon] = model

    # Validation predictions only.
    probabilities = model.predict(
        X_val,
        num_iteration=model.best_iteration,
    )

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
    )

    print(f"\n{horizon} Validation Results")
    print("-" * 40)
    print(f"Best iteration: {model.best_iteration}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC AUC:  {auc:.4f}")
    print(f"Brier:    {brier:.4f}")
    print(f"Log Loss: {loss:.4f}")

    # Save model.
    model.save_model(
        f"lightgbm_{horizon}.txt"
    )


# ============================================================
# 4. Feature importance
# ============================================================

print("\nFeature Importance")
print("=" * 60)

for horizon, model in models.items():

    importance = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importance(
            importance_type="gain"
        ),
    })

    importance = importance.sort_values(
        "importance",
        ascending=False,
    )

    print(f"\n{horizon}")
    print(importance.to_string(index=False))


print("\nAll three LightGBM models trained successfully!")
