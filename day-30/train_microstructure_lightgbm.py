
import os
import joblib
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    classification_report,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "data/splits"
MODEL_DIR = "models/microstructure"

HORIZONS = [10, 30, 60]

FEATURES = [
    "trade_count",
    "total_volume",
    "trade_imbalance",
    "order_book_imbalance",
    "spread_bps",
    "bid_volume",
    "ask_volume",
    "snapshot_age_seconds",
    "return_10s",
    "return_20s",
    "return_30s",
    "volatility_1m",
    "volume_change",
    "trade_count_change",
    "trade_book_difference",
]

os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset(horizon):

    target = f"target_{horizon}s"

    train_file = os.path.join(
        DATA_DIR,
        f"target_{horizon}s_train.csv"
    )

    validation_file = os.path.join(
        DATA_DIR,
        f"target_{horizon}s_validation.csv"
    )

    train = pd.read_csv(train_file)
    validation = pd.read_csv(validation_file)

    # Convert model inputs and labels to numeric.
    for dataset in [train, validation]:

        for column in FEATURES + [target]:
            dataset[column] = pd.to_numeric(
                dataset[column],
                errors="coerce"
            )

        if dataset[FEATURES + [target]].isna().any().any():
            raise ValueError(
                f"Missing values found in {target} dataset."
            )

    X_train = train[FEATURES]
    y_train = train[target].astype(int)

    X_validation = validation[FEATURES]
    y_validation = validation[target].astype(int)

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        validation,
    )


# ============================================================
# TRAIN MODEL
# ============================================================

def train_horizon(horizon):

    print("\n" + "=" * 65)
    print(f"LIGHTGBM MICROSTRUCTURE MODEL — {horizon}s")
    print("=" * 65)

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        validation_df,
    ) = load_dataset(horizon)

    print(f"\nTraining samples:   {len(X_train):,}")
    print(f"Validation samples: {len(X_validation):,}")

    # --------------------------------------------------------
    # MAJORITY CLASS BASELINE
    # --------------------------------------------------------

    majority_class = y_validation.value_counts().idxmax()

    baseline_predictions = [
        majority_class
    ] * len(y_validation)

    baseline_accuracy = accuracy_score(
        y_validation,
        baseline_predictions
    )

    print(
        f"\nValidation majority baseline: "
        f"{baseline_accuracy:.4f}"
    )

    # --------------------------------------------------------
    # LIGHTGBM MODEL
    # --------------------------------------------------------

    model = lgb.LGBMClassifier(

        objective="binary",

        n_estimators=500,
        learning_rate=0.03,

        num_leaves=15,
        max_depth=-1,

        min_child_samples=50,

        subsample=0.8,
        subsample_freq=1,

        colsample_bytree=0.8,

        reg_lambda=1.0,

        random_state=42,
        n_jobs=-1,

        verbosity=-1,
    )

    # --------------------------------------------------------
    # TRAIN WITH VALIDATION EARLY STOPPING
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train,

        eval_set=[
            (X_validation, y_validation)
        ],

        eval_metric=[
            "binary_logloss",
            "auc"
        ],

        callbacks=[
            lgb.early_stopping(
                stopping_rounds=50,
                verbose=True
            ),
            lgb.log_evaluation(
                period=50
            )
        ]
    )

    # --------------------------------------------------------
    # VALIDATION PREDICTIONS
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    auc = roc_auc_score(
        y_validation,
        probabilities
    )

    brier = brier_score_loss(
        y_validation,
        probabilities
    )

    loss = log_loss(
        y_validation,
        probabilities,
        labels=[0, 1]
    )

    print("\n" + "-" * 50)
    print("VALIDATION RESULTS")
    print("-" * 50)

    print(f"Best iteration:  {model.best_iteration_}")
    print(f"Baseline accuracy: {baseline_accuracy:.4f}")
    print(f"Model accuracy:    {accuracy:.4f}")
    print(f"ROC AUC:           {auc:.4f}")
    print(f"Brier score:       {brier:.4f}")
    print(f"Log loss:          {loss:.4f}")

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_validation,
            predictions
        )
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_validation,
            predictions,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------------

    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_,
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    print("\nFEATURE IMPORTANCE")
    print("-" * 50)
    print(importance.to_string(index=False))

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_path = os.path.join(
        MODEL_DIR,
        f"lightgbm_{horizon}s.pkl"
    )

    joblib.dump(
        model,
        model_path
    )

    # Save validation predictions for later analysis.
    results = pd.DataFrame({
        "interval_end": validation_df["interval_end"],
        "actual": y_validation.to_numpy(),
        "predicted": predictions,
        "probability_up": probabilities,
    })

    results_path = os.path.join(
        MODEL_DIR,
        f"validation_predictions_{horizon}s.csv"
    )

    results.to_csv(
        results_path,
        index=False
    )

    print(f"\nModel saved: {model_path}")
    print(f"Validation predictions saved: {results_path}")

    return {
        "horizon": horizon,
        "baseline_accuracy": baseline_accuracy,
        "accuracy": accuracy,
        "auc": auc,
        "brier": brier,
        "log_loss": loss,
        "best_iteration": model.best_iteration_,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("BTC MICROSTRUCTURE LIGHTGBM EXPERIMENT")
    print("=" * 65)

    results = []

    for horizon in HORIZONS:

        result = train_horizon(horizon)

        results.append(result)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("ALL HORIZONS — VALIDATION SUMMARY")
    print("=" * 65)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    summary.to_csv(
        os.path.join(
            MODEL_DIR,
            "validation_summary.csv"
        ),
        index=False
    )

    print("\nExperiment completed.")
    print("The test datasets have NOT been used.")


if __name__ == "__main__":
    main()
