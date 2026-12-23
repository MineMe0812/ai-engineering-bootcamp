
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# Load original market data
df = pd.read_csv("data/btc_5m_historical.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df = df.sort_values("timestamp").reset_index(drop=True)

# Build the actual latest 60-candle pattern
returns = df["close"].pct_change().dropna().to_numpy(dtype=np.float32)

current_window = returns[-60:]

mean = np.mean(current_window)
std = np.std(current_window)

if std < 1e-10:
    raise ValueError("Current pattern has almost zero volatility.")

current_pattern = ((current_window - mean) / std).reshape(1, -1)

latest_timestamp = df["timestamp"].iloc[-1]

# Load historical patterns and outcomes
data = np.load("data/btc_pattern_dataset.npz")

X = data["X"]
y = data["y"]
timestamps = pd.to_datetime(data["timestamps"], utc=True)

# Exclude overlapping patterns and immature future outcomes
exclusion_gap = pd.Timedelta(minutes=72 * 5)
cutoff = latest_timestamp - exclusion_gap

valid_mask = timestamps <= cutoff

historical_X = X[valid_mask]
historical_y = y[valid_mask]
historical_timestamps = timestamps[valid_mask]

# Unconditional historical baseline
baseline_up_rates = np.mean(historical_y > 0, axis=0)
baseline_avg_returns = np.mean(historical_y, axis=0)

print("\nUnconditional Historical Baseline")
print("=" * 50)

horizons = ["15 minutes", "30 minutes", "60 minutes"]

for i, horizon in enumerate(horizons):
    print(f"\n{horizon}")
    print(f"UP rate: {baseline_up_rates[i]:.2%}")
    print(f"Average return: {baseline_avg_returns[i] * 100:.4f}%")

K = 50
MIN_GAP_CANDLES = 60

knn = NearestNeighbors(
    n_neighbors=500,
    metric="euclidean",
    algorithm="brute",
    n_jobs=-1
)

knn.fit(historical_X)

distances, indices = knn.kneighbors(current_pattern)

selected_indices = []
selected_distances = []
selected_timestamps = []

for distance, index in zip(distances[0], indices[0]):

    candidate_time = historical_timestamps[index]

    if all(
        abs((candidate_time - selected_time).total_seconds())
        >= MIN_GAP_CANDLES * 5 * 60
        for selected_time in selected_timestamps
    ):
        selected_indices.append(index)
        selected_distances.append(distance)
        selected_timestamps.append(candidate_time)

    if len(selected_indices) == K:
        break

if len(selected_indices) < K:
    raise ValueError("Not enough independent historical patterns.")

selected_y = historical_y[selected_indices]

# Distance-weighted KNN
weights = 1.0 / (np.array(selected_distances) + 1e-8)
weights = weights / weights.sum()

weighted_up_rates = np.average(
    selected_y > 0,
    axis=0,
    weights=weights
)

weighted_avg_returns = np.average(
    selected_y,
    axis=0,
    weights=weights
)

print("\nDistance-Weighted KNN")
print("=" * 50)

for i, horizon in enumerate(["15 minutes", "30 minutes", "60 minutes"]):
    print(f"\n{horizon}")
    print(f"Weighted UP probability: {weighted_up_rates[i]:.2%}")
    print(f"Weighted average return: {weighted_avg_returns[i] * 100:.4f}%")

print(f"\nSelected independent neighbors: {len(selected_indices)}")

for i, horizon in enumerate(["15 minutes", "30 minutes", "60 minutes"]):
    outcomes = selected_y[:, i]

    print(f"\n{horizon}")
    print(f"UP: {np.sum(outcomes > 0)}/{K}")
    print(f"UP rate: {np.mean(outcomes > 0):.2%}")
    print(f"Average return: {np.mean(outcomes) * 100:.4f}%")
    print(f"Median return: {np.median(outcomes) * 100:.4f}%")
