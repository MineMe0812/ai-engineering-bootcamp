
import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, brier_score_loss


# ============================================================
# 1. Configuration
# ============================================================

DATA_PATH = "data/btc_1m_pattern_dataset_v2.npz"
OUTPUT_PATH = "data/btc_knn_v2_walk_forward_results.csv"

K = 50
CANDIDATE_STEP = 5
MIN_SEPARATION = 90
QUERY_INTERVAL = 30
TEST_DAYS = 60

HORIZONS = ["5m", "15m", "30m"]

CONTEXT_WEIGHT = 0.5
CANDIDATES = 2000


# ============================================================
# 2. Load V2 dataset
# ============================================================

data = np.load(DATA_PATH)

X = data["X"]
y = data["y"]

timestamps = pd.to_datetime(
    data["timestamps"],
    utc=True
)

context = np.column_stack([
    data["volatility_60m"],
    data["mean_return_60m"],
    data["trend_60m"],
]).astype(np.float32)

print("V2 Walk-Forward KNN Validation")
print("=" * 60)

print("Patterns:", X.shape)
print("Context features:", context.shape)
print("Future returns:", y.shape)


# ============================================================
# 3. Select query points
# ============================================================

start_time = timestamps[-1] - pd.Timedelta(days=TEST_DAYS)

query_indices = np.arange(
    np.searchsorted(timestamps, start_time),
    len(timestamps),
    QUERY_INTERVAL,
)

candidate_pool = np.arange(
    0,
    len(X),
    CANDIDATE_STEP
)

results = []

print("\nValidation configuration")
print("-" * 60)
print("Query points:", len(query_indices))
print("Candidate step:", CANDIDATE_STEP)
print("Query interval:", QUERY_INTERVAL)
print("Minimum separation:", MIN_SEPARATION)
print("Context weight:", CONTEXT_WEIGHT)


# ============================================================
# 4. Walk-forward validation
# ============================================================

for count, query_idx in enumerate(query_indices, start=1):

    query_time = timestamps[query_idx]

    cutoff = query_time - pd.Timedelta(
        minutes=MIN_SEPARATION
    )

    # Only use historical candidates whose labels have matured.
    eligible = candidate_pool[
        timestamps[candidate_pool] <= cutoff
    ]

    if len(eligible) < K:
        continue

    # --------------------------------------------------------
    # Fit scaler ONLY on eligible historical context
    # --------------------------------------------------------

    scaler = StandardScaler()

    historical_context = scaler.fit_transform(
        context[eligible]
    ).astype(np.float32)

    query_context = scaler.transform(
        context[query_idx].reshape(1, -1)
    ).astype(np.float32)

    # --------------------------------------------------------
    # Combine normalized shape and weighted context
    # --------------------------------------------------------

    historical_combined = np.concatenate(
        [
            X[eligible],
            historical_context * CONTEXT_WEIGHT,
        ],
        axis=1,
    ).astype(np.float32)

    query_combined = np.concatenate(
        [
            X[query_idx],
            query_context[0] * CONTEXT_WEIGHT,
        ]
    ).reshape(1, -1).astype(np.float32)

    # --------------------------------------------------------
    # Find nearest historical patterns
    # --------------------------------------------------------

    knn = NearestNeighbors(
        n_neighbors=min(CANDIDATES, len(eligible)),
        metric="euclidean",
        algorithm="brute",
        n_jobs=-1,
    )

    knn.fit(historical_combined)

    distances, local_indices = knn.kneighbors(
        query_combined
    )

    selected = []
    selected_times = []

    for distance, local_idx in zip(
        distances[0],
        local_indices[0],
    ):

        global_idx = eligible[local_idx]
        candidate_time = timestamps[global_idx]

        separated = all(
            abs(
                (candidate_time - previous).total_seconds()
            ) >= MIN_SEPARATION * 60
            for previous in selected_times
        )

        if separated:
            selected.append(global_idx)
            selected_times.append(candidate_time)

        if len(selected) == K:
            break

    if len(selected) < K:
        continue

    # --------------------------------------------------------
    # Calculate predictions
    # --------------------------------------------------------

    neighbor_returns = y[selected]

    actual = y[query_idx]

    # Historical expanding baseline
    baseline_returns = y[eligible]

    row = {
        "timestamp": query_time,
    }

    for col, horizon in enumerate(HORIZONS):

        knn_probability = np.mean(
            neighbor_returns[:, col] > 0
        )

        baseline_probability = np.mean(
            baseline_returns[:, col] > 0
        )

        row[f"{horizon}_probability"] = knn_probability

        row[f"{horizon}_baseline"] = baseline_probability

        row[f"{horizon}_actual"] = int(
            actual[col] > 0
        )

        row[f"{horizon}_return"] = actual[col]

    results.append(row)

    if count % 100 == 0:
        print(
            f"Processed {count}/{len(query_indices)} queries"
        )


# ============================================================
# 5. Evaluate results
# ============================================================

result_df = pd.DataFrame(results)

if result_df.empty:
    raise RuntimeError(
        "No validation predictions were generated."
    )

for horizon in HORIZONS:

    actual = result_df[f"{horizon}_actual"]

    knn_prob = result_df[f"{horizon}_probability"]

    baseline_prob = result_df[f"{horizon}_baseline"]

    knn_predictions = (
        knn_prob >= 0.5
    ).astype(int)

    baseline_predictions = (
        baseline_prob >= 0.5
    ).astype(int)

    print(f"\n{horizon} Results")
    print("-" * 45)

    print(
        "KNN Accuracy:",
        round(accuracy_score(actual, knn_predictions), 4)
    )

    print(
        "Baseline Accuracy:",
        round(accuracy_score(actual, baseline_predictions), 4)
    )

    print(
        "KNN Brier:",
        round(brier_score_loss(actual, knn_prob), 4)
    )

    print(
        "Baseline Brier:",
        round(brier_score_loss(actual, baseline_prob), 4)
    )


# ============================================================
# 6. Save V2 results
# ============================================================

result_df.to_csv(
    OUTPUT_PATH,
    index=False,
)

print("\nPredictions saved:")
print(OUTPUT_PATH)

print("\nTotal evaluated queries:", len(result_df))
