
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


# ============================================================
# 1. Configuration
# ============================================================

DATA_PATH = "data/btc_1m_pattern_dataset_v2.npz"

K = 50
CANDIDATES = 2000
MIN_SEPARATION_MINUTES = 90

# Context influence relative to shape similarity
CONTEXT_WEIGHT = 0.5


# ============================================================
# 2. Load V2 dataset
# ============================================================

data = np.load(DATA_PATH)

X = data["X"]
y = data["y"]
timestamps = data["timestamps"]

context = np.column_stack([
    data["volatility_60m"],
    data["mean_return_60m"],
    data["trend_60m"],
])

timestamps = timestamps.astype("datetime64[ns]")

print("V2 dataset loaded")
print("=" * 50)
print(f"Patterns: {X.shape}")
print(f"Context features: {context.shape}")


# ============================================================
# 3. Scale context features
# ============================================================

scaler = StandardScaler()

context_scaled = scaler.fit_transform(context).astype(np.float32)

# Weight context separately from normalized shape
context_weighted = context_scaled * CONTEXT_WEIGHT

# Combine shape and context
X_combined = np.concatenate(
    [X, context_weighted],
    axis=1
).astype(np.float32)

print(f"Combined representation: {X_combined.shape}")


# ============================================================
# 4. Build latest query from raw historical data
# ============================================================

import pandas as pd

raw = pd.read_csv("data/btc_1m_historical.csv")

raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)

raw = raw.sort_values("timestamp").reset_index(drop=True)

raw_returns = raw["close"].pct_change().dropna().to_numpy()

latest_window = raw_returns[-60:]

if len(latest_window) != 60:
    raise ValueError("Insufficient data for latest pattern.")

if np.std(latest_window) < 1e-10:
    raise ValueError("Latest pattern has insufficient variation.")

mean = latest_window.mean()
std = latest_window.std()

latest_pattern = ((latest_window - mean) / std).astype(np.float32)

latest_context = np.array([[
    np.std(latest_window),
    np.mean(latest_window),
    np.prod(1 + latest_window) - 1,
]], dtype=np.float32)

latest_context_scaled = scaler.transform(latest_context).astype(np.float32)

latest_context_weighted = latest_context_scaled * CONTEXT_WEIGHT

query = np.concatenate(
    [latest_pattern, latest_context_weighted[0]]
).reshape(1, -1)

query_time = raw["timestamp"].iloc[-1]

print(f"\nQuery timestamp: {query_time}")


# ============================================================
# 5. Filter eligible historical patterns
# ============================================================

cutoff = np.datetime64(
    query_time.to_datetime64() -
    np.timedelta64(MIN_SEPARATION_MINUTES, "m")
)

eligible = np.where(timestamps <= cutoff)[0]

if len(eligible) < K:
    raise ValueError("Not enough eligible historical patterns.")

print(f"Eligible historical patterns: {len(eligible)}")


# ============================================================
# 6. Find nearest historical patterns
# ============================================================

candidate_indices = eligible

model = NearestNeighbors(
    n_neighbors=min(CANDIDATES, len(candidate_indices)),
    metric="euclidean",
    algorithm="brute",
    n_jobs=-1,
)

model.fit(X_combined[candidate_indices])

distances, local_indices = model.kneighbors(query)

selected = []
selected_distances = []
selected_times = []

for distance, local_idx in zip(distances[0], local_indices[0]):

    original_idx = candidate_indices[local_idx]
    candidate_time = timestamps[original_idx]

    if all(
        abs(candidate_time - previous_time) >=
        np.timedelta64(MIN_SEPARATION_MINUTES, "m")
        for previous_time in selected_times
    ):
        selected.append(original_idx)
        selected_distances.append(distance)
        selected_times.append(candidate_time)

    if len(selected) == K:
        break

if len(selected) < K:
    raise ValueError("Could not find enough separated neighbors.")

selected = np.asarray(selected)

print(f"Neighbors selected: {len(selected)}")
print(f"Average distance: {np.mean(selected_distances):.6f}")


# ============================================================
# 7. Analyze future outcomes
# ============================================================

neighbor_returns = y[selected]

for col, horizon in enumerate(["5m", "15m", "30m"]):

    outcomes = neighbor_returns[:, col]

    up_probability = np.mean(outcomes > 0)
    down_probability = np.mean(outcomes <= 0)

    print(f"\n{horizon} Prediction")
    print("-" * 50)

    print(f"UP: {up_probability:.2%}")
    print(f"DOWN: {down_probability:.2%}")

    print(f"Mean return: {np.mean(outcomes):.4%}")
    print(f"Median return: {np.median(outcomes):.4%}")


# ============================================================
# 8. Display closest matches
# ============================================================

print("\nTop 10 historical matches")
print("-" * 50)

for idx, distance in zip(selected[:10], selected_distances[:10]):
    print(
        f"{timestamps[idx]} | "
        f"Distance: {distance:.4f}"
    )
