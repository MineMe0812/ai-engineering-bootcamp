
import numpy as np
import pandas as pd

# Configuration
DATA_PATH = "data/btc_1m_historical.csv"
WINDOW_SIZE = 60
HORIZONS = [5, 15, 30]  # 15, 30, 60 minutes

# Load historical data
df = pd.read_csv(DATA_PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

df = df.sort_values("timestamp").reset_index(drop=True)

# Calculate percentage returns
df["price_return"] = df["close"].pct_change()

returns = df["price_return"].to_numpy()
close = df["close"].to_numpy()

patterns = []
future_returns = []
pattern_timestamps = []

# Generate historical sliding windows
for i in range(WINDOW_SIZE, len(df) - max(HORIZONS)):

    window = returns[i - WINDOW_SIZE + 1:i + 1]

    # Normalize each window independently
    mean = np.mean(window)
    std = np.std(window)

    if std < 1e-10:
        continue

    normalized_window = (window - mean) / std

    # Future price returns
    outcomes = [
        close[i + horizon] / close[i] - 1
        for horizon in HORIZONS
    ]

    patterns.append(normalized_window)
    future_returns.append(outcomes)
    pattern_timestamps.append(df["timestamp"].iloc[i])

# Convert to NumPy arrays
X = np.array(patterns, dtype=np.float32)
y = np.array(future_returns, dtype=np.float32)

timestamps = pd.Series(pattern_timestamps)

# Save dataset
np.savez_compressed(
    "data/btc_1m_pattern_dataset.npz",
    X=X,
    y=y,
    timestamps=np.asarray(timestamps.astype(str).to_numpy(), dtype="U32"),
)

print("BTC Pattern Dataset Created")
print("=" * 40)
print("Pattern shape:", X.shape)
print("Future returns shape:", y.shape)
print("Pattern window:", WINDOW_SIZE, "candles")
print("Forecast horizons:", HORIZONS)
print("Missing values:", np.isnan(X).sum())
print("Infinite values:", np.isinf(X).sum())
print("Dataset saved: data/btc_1m_pattern_dataset.npz")
