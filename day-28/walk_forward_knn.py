
import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, brier_score_loss

# Configuration
DATA_PATH = "data/btc_1m_pattern_dataset.npz"

K = 50
CANDIDATE_STEP = 5       # Sample historical candidates every 5 minutes
MIN_SEPARATION = 90      # Minutes
QUERY_INTERVAL = 30     # 12 hours
TEST_DAYS = 60

HORIZONS = ["5m", "15m", "30m"]

data = np.load(DATA_PATH)

X = data["X"]
y = data["y"]
timestamps = pd.to_datetime(data["timestamps"], utc=True)

# Select query points from the latest 60 days
start_time = timestamps[-1] - pd.Timedelta(days=TEST_DAYS)

query_indices = np.arange(
    np.searchsorted(timestamps, start_time),
    len(timestamps),
    QUERY_INTERVAL,
)

# Downsample historical candidate pool
candidate_pool = np.arange(0, len(X), CANDIDATE_STEP)

results = []

print("Walk-Forward KNN Validation")
print("=" * 60)
print("Query points:", len(query_indices))
print("Historical candidate sampling:", CANDIDATE_STEP, "minutes")

for count, query_idx in enumerate(query_indices, start=1):

    query_time = timestamps[query_idx]
    query = X[query_idx].reshape(1, -1)

    # Historical patterns must be old enough that
    # their full 30-minute outcomes are already known.
    cutoff = query_time - pd.Timedelta(minutes=MIN_SEPARATION)

    eligible = candidate_pool[
        timestamps[candidate_pool] <= cutoff
    ]

    if len(eligible) < 100:
        continue

    knn = NearestNeighbors(
        n_neighbors=min(2000, len(eligible)),
        metric="euclidean",
        algorithm="brute",
        n_jobs=-1,
    )

    knn.fit(X[eligible])

    distances, local_indices = knn.kneighbors(query)

    selected = []
    selected_times = []

    for distance, local_idx in zip(
        distances[0], local_indices[0]
    ):
        global_idx = eligible[local_idx]
        candidate_time = timestamps[global_idx]

        separated = all(
            abs((candidate_time - previous).total_seconds())
            >= MIN_SEPARATION * 60
            for previous in selected_times
        )

        if separated:
            selected.append(global_idx)
            selected_times.append(candidate_time)

        if len(selected) == K:
            break

    if len(selected) < K:
        continue

    neighbor_returns = y[selected]

    # Actual future outcome of the query pattern
    actual = y[query_idx]

    # Historical frequency baseline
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
        row[f"{horizon}_actual"] = int(actual[col] > 0)
        row[f"{horizon}_return"] = actual[col]

    results.append(row)

    if count % 10 == 0:
        print(f"Processed {count}/{len(query_indices)} queries")

# Results
result_df = pd.DataFrame(results)

if result_df.empty:
    raise RuntimeError("No validation predictions were generated")

for horizon in HORIZONS:

    actual = result_df[f"{horizon}_actual"]

    knn_prob = result_df[f"{horizon}_probability"]
    baseline_prob = result_df[f"{horizon}_baseline"]

    knn_predictions = (knn_prob >= 0.5).astype(int)
    baseline_predictions = (baseline_prob >= 0.5).astype(int)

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

result_df.to_csv(
    "data/btc_knn_walk_forward_results.csv",
    index=False,
)

print("\nPredictions saved:")
print("data/btc_knn_walk_forward_results.csv")
print("\nTotal evaluated queries:", len(result_df))
