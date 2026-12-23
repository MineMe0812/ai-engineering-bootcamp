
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

print("BTC Final Out-of-Sample Test")
print("=" * 65)


# ============================================================
# 2. Define test boundaries
# ============================================================

TRAIN_RATIO = 0.70
VALIDATION_END_RATIO = 0.85

K = 50
MIN_GAP_CANDLES = 72
STEP_SIZE = 60
MAX_KNN_CANDIDATES = 2000

train_end = int(len(X) * TRAIN_RATIO)
test_start = int(len(X) * VALIDATION_END_RATIO)

# Training pool includes training and validation periods.
# Remove the final embargo before the test period.
test_start_with_gap = test_start + MIN_GAP_CANDLES

train_indices = np.arange(
    test_start
)

first_test_time = timestamps[test_start_with_gap]

cutoff_time = (
    first_test_time
    - pd.Timedelta(minutes=MIN_GAP_CANDLES * 5)
)

train_indices = train_indices[
    timestamps[train_indices] <= cutoff_time
]

test_indices = np.arange(
    test_start_with_gap,
    len(X)
)

evaluation_indices = test_indices[::STEP_SIZE]

train_X = X[train_indices]
train_y = y[train_indices]

print("\nTest Configuration")
print("=" * 65)

print("Training + validation samples:", len(train_indices))
print("Reserved test samples:", len(X) - test_start)
print("Test evaluation points:", len(evaluation_indices))
print("Training ends:", timestamps[train_indices[-1]])
print("Test starts:", timestamps[test_start_with_gap])
print("Test ends:", timestamps[-1])


# ============================================================
# 3. Train Logistic Regression
# ============================================================

HORIZONS = {
    "15m": 0,
    "30m": 1,
    "60m": 2,
}

logistic_models = {}

print("\nTraining Logistic Regression")
print("=" * 65)

for name, horizon_idx in HORIZONS.items():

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

    logistic_models[name] = model

    print(f"{name}: {len(train_X)} samples")


# ============================================================
# 4. Prepare baselines and KNN
# ============================================================

historical_up_rates = np.mean(
    train_y > 0,
    axis=0
)

knn = NearestNeighbors(
    n_neighbors=min(
        MAX_KNN_CANDIDATES,
        len(train_X)
    ),
    metric="euclidean",
    algorithm="brute",
    n_jobs=-1
)

knn.fit(train_X)


# ============================================================
# 5. Generate final test predictions
# ============================================================

predictions = []

print("\nGenerating Test Predictions")
print("=" * 65)

for current_idx in evaluation_indices:

    query = X[current_idx].reshape(1, -1)

    distances, local_indices = knn.kneighbors(query)

    selected_local = []
    selected_distances = []
    selected_global = []

    for distance, local_idx in zip(
        distances[0],
        local_indices[0]
    ):

        global_idx = train_indices[local_idx]

        independent = all(
            abs(global_idx - previous_idx)
            >= MIN_GAP_CANDLES
            for previous_idx in selected_global
        )

        if independent:
            selected_local.append(local_idx)
            selected_distances.append(distance)
            selected_global.append(global_idx)

        if len(selected_local) == K:
            break

    if len(selected_local) < K:
        continue

    neighbor_returns = train_y[selected_local]

    weights = 1.0 / (
        np.asarray(selected_distances) + 1e-8
    )
    weights /= weights.sum()

    knn_probabilities = np.average(
        neighbor_returns > 0,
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
        "logistic_probabilities": logistic_probabilities,
    })


print("\nPredictions Generated:", len(predictions))
print("Skipped:", len(evaluation_indices) - len(predictions))

if len(predictions) < 10:
    raise RuntimeError("Too few test predictions generated.")


# ============================================================
# 6. Evaluate models
# ============================================================

results = []
prediction_rows = []

print("\nFinal Test Results")
print("=" * 65)

for name, horizon_idx in HORIZONS.items():

    actual_returns = np.array([
        item["actual_returns"][horizon_idx]
        for item in predictions
    ])

    actual_labels = (
        actual_returns > 0
    ).astype(int)

    benchmarks = {
        "Constant 50%": np.full(
            len(predictions), 0.5
        ),
        "Historical baseline": np.full(
            len(predictions),
            historical_up_rates[horizon_idx]
        ),
        "Distance-weighted KNN": np.array([
            item["knn_probabilities"][horizon_idx]
            for item in predictions
        ]),
        "Logistic Regression": np.array([
            item["logistic_probabilities"][name]
            for item in predictions
        ]),
    }

    print(f"\n{name}")
    print("-" * 65)

    for model_name, probabilities in benchmarks.items():

        accuracy = accuracy_score(
            actual_labels,
            probabilities >= 0.5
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
            "horizon": name,
            "model": model_name,
            "accuracy": accuracy,
            "roc_auc": auc,
            "brier": brier,
            "log_loss": loss,
        })

        print(f"\n{model_name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"ROC AUC:  {auc:.4f}")
        print(f"Brier:    {brier:.4f}")
        print(f"Log Loss: {loss:.4f}")

        for i, item in enumerate(predictions):
            prediction_rows.append({
                "timestamp": item["timestamp"],
                "horizon": name,
                "model": model_name,
                "probability_up": probabilities[i],
                "actual_up": actual_labels[i],
                "actual_return": actual_returns[i],
            })

    print(f"\nActual UP rate: {actual_labels.mean():.2%}")
    print(
        f"Average actual return: "
        f"{actual_returns.mean() * 100:.4f}%"
    )


# ============================================================
# 7. Save results
# ============================================================

pd.DataFrame(results).to_csv(
    "data/btc_final_test_metrics.csv",
    index=False
)

pd.DataFrame(prediction_rows).to_csv(
    "data/btc_final_test_predictions.csv",
    index=False
)

print("\nSaved:")
print("data/btc_final_test_metrics.csv")
print("data/btc_final_test_predictions.csv")

print("\nFinal Test Evaluation Complete")
