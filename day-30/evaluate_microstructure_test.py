
import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
    classification_report,
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "data/splits"
MODEL_DIR = "models/microstructure"

HORIZON = 10
TARGET = "target_10s"

# Selected from validation, not test.
BEST_ITERATION = 12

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

def load_split(name):

    path = os.path.join(
        DATA_DIR,
        f"target_{HORIZON}s_{name}.csv"
    )

    df = pd.read_csv(path)

    df["interval_end"] = pd.to_datetime(
        df["interval_end"],
        utc=True
    )

    for column in FEATURES + [TARGET]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError(
            f"Missing values found in {name} dataset."
        )

    if not df[TARGET].isin([0, 1]).all():
        raise ValueError(
            f"Invalid labels found in {name} dataset."
        )

    return df


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 65)
    print("BTC MICROSTRUCTURE — FINAL 10s TEST")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. LOAD SPLITS
    # --------------------------------------------------------

    train = load_split("train")
    validation = load_split("validation")
    test = load_split("test")

    print("\nDATASET SIZES")
    print("-" * 45)

    print(f"Training:   {len(train):,}")
    print(f"Validation: {len(validation):,}")
    print(f"Test:       {len(test):,}")

    # --------------------------------------------------------
    # 2. COMBINE TRAINING AND VALIDATION
    # --------------------------------------------------------

    fit_data = pd.concat(
        [train, validation],
        ignore_index=True
    ).sort_values(
        "interval_end"
    ).reset_index(drop=True)

    X_fit = fit_data[FEATURES]
    y_fit = fit_data[TARGET].astype(int)

    X_test = test[FEATURES]
    y_test = test[TARGET].astype(int)

    print("\nFINAL TRAINING DATA")
    print("-" * 45)
    print(f"Samples: {len(X_fit):,}")
    print(f"UP:      {(y_fit == 1).sum():,}")
    print(f"DOWN:    {(y_fit == 0).sum():,}")

    # --------------------------------------------------------
    # 3. BASELINE FROM TRAINING DATA
    # --------------------------------------------------------

    majority_class = int(
        y_fit.value_counts().idxmax()
    )

    baseline_predictions = np.full(
        len(y_test),
        majority_class
    )

    baseline_probability = float(y_fit.mean())

    baseline_probabilities = np.full(
        len(y_test),
        baseline_probability
    )

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_predictions
    )

    baseline_brier = brier_score_loss(
        y_test,
        baseline_probabilities
    )

    baseline_logloss = log_loss(
        y_test,
        baseline_probabilities,
        labels=[0, 1]
    )

    # --------------------------------------------------------
    # 4. TRAIN FINAL MODEL
    # --------------------------------------------------------

    print("\nTRAINING FINAL MODEL")
    print("-" * 45)

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=BEST_ITERATION,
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

    model.fit(
        X_fit,
        y_fit
    )

    print(
        f"Final model trained with "
        f"{BEST_ITERATION} iterations."
    )

    # --------------------------------------------------------
    # 5. PREDICT TEST DATA
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    # --------------------------------------------------------
    # 6. TEST METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    brier = brier_score_loss(
        y_test,
        probabilities
    )

    loss = log_loss(
        y_test,
        probabilities,
        labels=[0, 1]
    )

    # --------------------------------------------------------
    # 7. PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("UNTOUCHED TEST RESULTS")
    print("=" * 65)

    print(f"\nBaseline majority accuracy: {baseline_accuracy:.4f}")
    print(f"Model accuracy:             {accuracy:.4f}")
    print(f"Balanced accuracy:          {balanced_accuracy:.4f}")

    print(f"\nBaseline Brier:              {baseline_brier:.4f}")
    print(f"Model Brier:                 {brier:.4f}")

    print(f"\nBaseline log loss:           {baseline_logloss:.4f}")
    print(f"Model log loss:              {loss:.4f}")

    print(f"\nROC AUC:                     {auc:.4f}")

    print("\nCONFUSION MATRIX")
    print("-" * 45)

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    print("\nCLASSIFICATION REPORT")
    print("-" * 45)

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # 8. PROBABILITY DISTRIBUTION
    # --------------------------------------------------------

    print("\nPREDICTED PROBABILITY DISTRIBUTION")
    print("-" * 45)

    print(
        pd.Series(probabilities).describe().to_string()
    )

    # --------------------------------------------------------
    # 9. FEATURE IMPORTANCE
    # --------------------------------------------------------

    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False
    )

    print("\nFEATURE IMPORTANCE")
    print("-" * 45)

    print(
        importance.to_string(index=False)
    )

    # --------------------------------------------------------
    # 10. SAVE MODEL AND RESULTS
    # --------------------------------------------------------

    model_path = os.path.join(
        MODEL_DIR,
        "lightgbm_10s_final.pkl"
    )

    joblib.dump(
        model,
        model_path
    )

    results = pd.DataFrame({
        "interval_end": test["interval_end"],
        "actual": y_test.to_numpy(),
        "predicted": predictions,
        "probability_up": probabilities,
    })

    results_path = os.path.join(
        MODEL_DIR,
        "test_predictions_10s.csv"
    )

    results.to_csv(
        results_path,
        index=False
    )

    importance_path = os.path.join(
        MODEL_DIR,
        "feature_importance_10s.csv"
    )

    importance.to_csv(
        importance_path,
        index=False
    )

    print("\nSAVED FILES")
    print("-" * 45)

    print(model_path)
    print(results_path)
    print(importance_path)

    print("\nTest evaluation complete.")
    print("Do not tune the model against this test set.")


if __name__ == "__main__":
    main()
