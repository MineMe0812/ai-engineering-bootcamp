
import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)


# ============================================================
# 1. Load dataset
# ============================================================

data = np.load("data/btc_pattern_dataset.npz")

X = data["X"].astype(np.float32)
y = data["y"].astype(np.float32)
timestamps = pd.to_datetime(data["timestamps"], utc=True)

print("BTC Pattern Model Comparison")
print("=" * 65)

print("Patterns:", X.shape)
print("Future returns:", y.shape)
print("First timestamp:", timestamps.min())
print("Last timestamp:", timestamps.max())


# ============================================================
# 2. Chronological train / validation / test boundaries
# ============================================================

TRAIN_RATIO = 0.70
VALIDATION_END_RATIO = 0.85

K = 50
MIN_GAP_CANDLES = 72
STEP_SIZE = 60
MAX_KNN_CANDIDATES = 2000

train_end = int(len(X) * TRAIN_RATIO)
validation_end = int(len(X) * VALIDATION_END_RATIO)

# Leave a 72-candle gap between training and validation.
validation_start = train_end + MIN_GAP_CANDLES

train_indices = np.arange(train_end)

# Additional timestamp-based embargo.
first_validation_time = timestamps[validation_start]
train_cutoff = (
    first_validation_time
    - pd.Timedelta(minutes=MIN_GAP_CANDLES * 5)
)

train_indices = train_indices[
    timestamps[train_indices] <= train_cutoff
]

validation_indices = np.arange(
    validation_start,
    validation_end
)

# Evaluate every 60 candles (5 hours).
evaluation_indices = validation_indices[::STEP_SIZE]

train_X = X[train_indices]
train_y = y[train_indices]

print("\nData Split")
print("=" * 65)

print("Training samples:", len(train_indices))
print("Validation samples:", len(validation_indices))
print("Validation evaluation points:", len(evaluation_indices))
print("Test samples reserved:", len(X) - validation_end)

print("Training ends:", timestamps[train_indices[-1]])
print("Validation starts:", timestamps[validation_start])
print("Validation ends:", timestamps[validation_end - 1])


# ============================================================
# 3. Train Logistic Regression on training data only
# ============================================================

HORIZONS = {
    "15m": 0,
    "30m": 1,
    "60m": 2,
}

logistic_models = {}

print("\nTraining Logistic Regression")
print("=" * 65)

for horizon_name, horizon_idx in HORIZONS.items():

    labels = (
        train_y[:, horizon_idx] > 0
    ).astype(int)

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=500,
            random_state=42
        )
    )

    model.fit(train_X, labels)

    logistic_models[horizon_name] = model

    print(
        f"{horizon_name}: "
        f"{len(train_X)} training samples"
    )


# ============================================================
# 4. Prepare fixed historical baselines and KNN
# ============================================================

historical_up_rates = np.mean(
    train_y > 0,
    axis=0
)

knn = NearestNeighbors(
    n_neighbors=min(MAX_KNN_CANDIDATES, len(train_X)),
    metric="euclidean",
    algorithm="brute",
    n_jobs=-1
)

knn.fit(train_X)


# ============================================================
# 5. Generate validation predictions
# ============================================================

predictions = []

print("\nGenerating Validation Predictions")
print("=" * 65)

for current_idx in evaluation_indices:

    query = X[current_idx].reshape(1, -1)

    distances, local_indices = knn.kneighbors(query)

    selected_local_indices = []
    selected_distances = []
    selected_global_indices = []

    # Select temporally independent neighbors.
    for distance, local_idx in zip(
        distances[0],
        local_indices[0]
    ):

        global_idx = train_indices[local_idx]

        independent = all(
            abs(global_idx - previous_idx)
            >= MIN_GAP_CANDLES
            for previous_idx in selected_global_indices
        )

        if independent:
            selected_local_indices.append(local_idx)
            selected_distances.append(distance)
            selected_global_indices.append(global_idx)

        if len(selected_local_indices) == K:
            break

    if len(selected_local_indices) < K:
        continue

    neighbor_returns = train_y[selected_local_indices]

    weights = 1.0 / (
        np.asarray(selected_distances) + 1e-8
    )
    weights /= weights.sum()

    knn_probabilities = np.average(
        neighbor_returns > 0,
        axis=0,
        weights=weights
    )

    knn_returns = np.average(
        neighbor_returns,
        axis=0,
        weights=weights
    )

    logistic_probabilities = {
        name: model.predict_proba(query)[0, 1]
        for name, model in logistic_models.items()
    }

    predictions.append({
        "index": current_idx,
        "timestamp": timestamps[current_idx],
        "actual_returns": y[current_idx].copy(),
        "knn_probabilities": knn_probabilities,
        "knn_returns": knn_returns,
        "logistic_probabilities": logistic_probabilities,
    })


print("\nPredictions Completed")
print("=" * 65)
print("Generated:", len(predictions))
print("Skipped:", len(evaluation_indices) - len(predictions))

if len(predictions) < 10:
    raise RuntimeError(
        "Too few validation predictions. Check the split and KNN settings."
    )


# ============================================================
# 6. Evaluate all models
# ============================================================

print("\nValidation Benchmark Results")
print("=" * 65)

results = []

for horizon_name, horizon_idx in HORIZONS.items():

    actual_returns = np.array([
        item["actual_returns"][horizon_idx]
        for item in predictions
    ])

    actual_labels = (
        actual_returns > 0
    ).astype(int)

    constant_probs = np.full(
        len(predictions),
        0.5
    )

    historical_probs = np.full(
        len(predictions),
        historical_up_rates[horizon_idx]
    )

    knn_probs = np.array([
        item["knn_probabilities"][horizon_idx]
        for item in predictions
    ])

    logistic_probs = np.array([
        item["logistic_probabilities"][horizon_name]
        for item in predictions
    ])

    benchmarks = {
        "Constant 50%": constant_probs,
        "Historical baseline": historical_probs,
        "Distance-weighted KNN": knn_probs,
        "Logistic Regression": logistic_probs,
    }

    print(f"\n{horizon_name}")
    print("-" * 65)

    for model_name, probabilities in benchmarks.items():

        predicted_labels = (
            probabilities >= 0.5
        ).astype(int)

        accuracy = accuracy_score(
            actual_labels,
            predicted_labels
        )

        auc = roc_auc_score(
            actual_labels,
            probabilities
        )

        brier = brier_score_loss(
            actual_labels,
            probabilities
        )

        loss = log_loss(
            actual_labels,
            probabilities,
            labels=[0, 1]
        )

        results.append({
            "horizon": horizon_name,
            "model": model_name,
            "accuracy": accuracy,
            "roc_auc": auc,
            "brier": brier,
            "log_loss": loss,
        })

        print(f"\n{model_name}")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"ROC AUC:   {auc:.4f}")
        print(f"Brier:     {brier:.4f}")
        print(f"Log Loss:  {loss:.4f}")
        print(f"Mean UP probability: {probabilities.mean():.2%}")

    print(f"\nActual UP rate: {actual_labels.mean():.2%}")
    print(
        "Average actual return: "
        f"{actual_returns.mean() * 100:.4f}%"
    )


# ============================================================
# 7. Save validation results
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/btc_validation_model_comparison.csv",
    index=False
)

print("\nResults saved:")
print("data/btc_validation_model_comparison.csv")

print("\nValidation Finished")
print("The final 15% test period was not evaluated.")
