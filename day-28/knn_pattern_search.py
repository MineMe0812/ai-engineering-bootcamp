
import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors

# Configuration
DATA_PATH = "data/btc_1m_pattern_dataset.npz"

K = 50
CANDIDATES = 2000
MIN_SEPARATION_MINUTES = 90

HORIZONS = ["5m", "15m", "30m"]

# Load dataset
data = np.load(DATA_PATH)

X = data["X"]
y = data["y"]
timestamps = pd.to_datetime(data["timestamps"], utc=True)

print("Loaded patterns:", X.shape)

# Use the latest available pattern as our query
# Build the query from the latest raw market candles
raw = pd.read_csv("data/btc_1m_historical.csv")

raw["timestamp"] = pd.to_datetime(
    raw["timestamp"], utc=True
)

raw = raw.sort_values("timestamp").reset_index(drop=True)

# Calculate returns using the same method as dataset preparation
raw_returns = raw["close"].pct_change().dropna().to_numpy()

# Latest 60 one-minute returns
latest_window = raw_returns[-60:]

if len(latest_window) != 60:
    raise ValueError("Not enough candles for a 60-minute pattern")

if np.any(np.diff(raw["timestamp"].tail(61).astype("int64")) != 60_000_000_000):
    raise ValueError("Latest 60-minute window contains missing intervals")

# Normalize exactly like historical patterns
mean = latest_window.mean()
std = latest_window.std()

if std < 1e-10:
    raise ValueError("Latest pattern has almost zero volatility")

query = ((latest_window - mean) / std).astype(
    np.float32
).reshape(1, -1)

query_time = raw["timestamp"].iloc[-1]

# Exclude recent patterns
cutoff = query_time - pd.Timedelta(
    minutes=MIN_SEPARATION_MINUTES
)

eligible_mask = timestamps <= cutoff

candidate_indices = np.flatnonzero(eligible_mask)
candidate_X = X[candidate_indices]

print("Query timestamp:", query_time)
print("Eligible historical patterns:", len(candidate_X))

# Find nearest candidates
n_candidates = min(CANDIDATES, len(candidate_X))

knn = NearestNeighbors(
    n_neighbors=n_candidates,
    metric="euclidean",
    algorithm="brute",
    n_jobs=-1,
)

knn.fit(candidate_X)

distances, indices = knn.kneighbors(query)

# Select neighbors with temporal separation
selected = []
selected_times = []

for distance, local_index in zip(
    distances[0],
    indices[0]
):
    global_index = candidate_indices[local_index]
    candidate_time = timestamps[global_index]

    separated = all(
        abs((candidate_time - previous).total_seconds())
        >= MIN_SEPARATION_MINUTES * 60
        for previous in selected_times
    )

    if separated:
        selected.append((global_index, distance))
        selected_times.append(candidate_time)

    if len(selected) == K:
        break

if len(selected) < K:
    raise RuntimeError(
        f"Only found {len(selected)} separated neighbors. "
        "Increase CANDIDATES."
    )

# Collect outcomes
neighbor_indices = [item[0] for item in selected]
neighbor_distances = np.array([item[1] for item in selected])

neighbor_returns = y[neighbor_indices]

print("\nKNN Pattern Search")
print("=" * 55)
print("Query time:", query_time)
print("Neighbors selected:", len(selected))
print("Average distance:", neighbor_distances.mean())

# Analyze future returns
for column, horizon in enumerate(HORIZONS):

    outcomes = neighbor_returns[:, column]

    up_rate = np.mean(outcomes > 0)
    mean_return = np.mean(outcomes)
    median_return = np.median(outcomes)

    print(f"\n{horizon} Prediction")
    print("-" * 40)
    print(f"UP probability: {up_rate:.2%}")
    print(f"DOWN probability: {1 - up_rate:.2%}")
    print(f"Mean return: {mean_return:.4%}")
    print(f"Median return: {median_return:.4%}")

# Show closest matches
print("\nTop 10 Historical Matches")
print("-" * 55)

for rank, (global_index, distance) in enumerate(
    selected[:10], start=1
):
    print(
        f"{rank:02d}. "
        f"{timestamps[global_index]} | "
        f"Distance: {distance:.4f}"
    )
