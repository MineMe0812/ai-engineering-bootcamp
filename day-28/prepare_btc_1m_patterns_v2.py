
import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

DATA_PATH = "data/btc_1m_historical.csv"
OUTPUT_PATH = "data/btc_1m_pattern_dataset_v2.npz"

WINDOW_SIZE = 60
HORIZONS = [5, 15, 30]


# ============================================================
# 2. Load historical BTC data
# ============================================================

df = pd.read_csv(DATA_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

df = df.sort_values("timestamp").reset_index(drop=True)

# Check for missing one-minute intervals
time_diffs = df["timestamp"].diff().dropna()

if not (time_diffs == pd.Timedelta(minutes=1)).all():
    raise ValueError("Historical data contains missing or irregular intervals.")

df["price_return"] = df["close"].pct_change()

returns = df["price_return"].to_numpy()
close = df["close"].to_numpy()
timestamps = df["timestamp"].to_numpy()

print("Historical data loaded")
print("=" * 50)
print(f"Total candles: {len(df)}")
print(f"First candle: {df['timestamp'].iloc[0]}")
print(f"Last candle: {df['timestamp'].iloc[-1]}")


# ============================================================
# 3. Initialize storage
# ============================================================

patterns = []
future_returns = []
pattern_timestamps = []

volatility_features = []
mean_return_features = []
trend_features = []


# ============================================================
# 4. Generate patterns and context features
# ============================================================

for i in range(WINDOW_SIZE, len(df) - max(HORIZONS)):

    # Last 60 one-minute returns
    window = returns[i - WINDOW_SIZE + 1:i + 1]

    if len(window) != WINDOW_SIZE:
        continue

    if not np.isfinite(window).all():
        continue

    mean = np.mean(window)
    std = np.std(window)

    if std < 1e-10:
        continue

    # Normalize price shape
    normalized_window = (window - mean) / std

    # Context features
    volatility_60m = np.std(window)
    mean_return_60m = np.mean(window)

    # Compound return across the 60-minute window
    trend_60m = np.prod(1 + window) - 1

    # Future returns
    outcomes = [
        close[i + horizon] / close[i] - 1
        for horizon in HORIZONS
    ]

    # Store values
    patterns.append(normalized_window)
    future_returns.append(outcomes)
    pattern_timestamps.append(timestamps[i])

    volatility_features.append(volatility_60m)
    mean_return_features.append(mean_return_60m)
    trend_features.append(trend_60m)


# ============================================================
# 5. Convert to NumPy arrays
# ============================================================

X = np.asarray(patterns, dtype=np.float32)
y = np.asarray(future_returns, dtype=np.float32)

volatility = np.asarray(volatility_features, dtype=np.float32)
mean_return = np.asarray(mean_return_features, dtype=np.float32)
trend = np.asarray(trend_features, dtype=np.float32)

pattern_times = np.asarray(
    pattern_timestamps,
    dtype="datetime64[ns]"
)


# ============================================================
# 6. Validate dataset
# ============================================================

assert len(X) == len(y) == len(volatility)
assert len(X) == len(mean_return) == len(trend)
assert X.shape[1] == WINDOW_SIZE
assert y.shape[1] == len(HORIZONS)

assert np.isfinite(X).all()
assert np.isfinite(y).all()
assert np.isfinite(volatility).all()
assert np.isfinite(mean_return).all()
assert np.isfinite(trend).all()

assert len(np.unique(pattern_times)) == len(pattern_times)
assert np.all(np.diff(pattern_times) > np.timedelta64(0, "s"))


# ============================================================
# 7. Save V2 dataset
# ============================================================

np.savez_compressed(
    OUTPUT_PATH,
    X=X,
    y=y,
    timestamps=pattern_times.astype(str),
    volatility_60m=volatility,
    mean_return_60m=mean_return,
    trend_60m=trend,
)


# ============================================================
# 8. Display results
# ============================================================

print("\nBTC KNN V2 Pattern Dataset")
print("=" * 50)

print(f"Pattern shape: {X.shape}")
print(f"Future returns shape: {y.shape}")
print(f"Volatility shape: {volatility.shape}")
print(f"Mean return shape: {mean_return.shape}")
print(f"Trend shape: {trend.shape}")

print(f"\nPattern window: {WINDOW_SIZE} minutes")
print(f"Forecast horizons: {HORIZONS}")

print("\nContext feature statistics")
print("-" * 50)

for name, feature in [
    ("Volatility 60m", volatility),
    ("Mean return 60m", mean_return),
    ("Trend 60m", trend),
]:
    print(
        f"{name}: "
        f"mean={feature.mean():.8f}, "
        f"std={feature.std():.8f}, "
        f"min={feature.min():.8f}, "
        f"max={feature.max():.8f}"
    )

print("\nValidation")
print("-" * 50)
print(f"Missing values: {np.isnan(X).sum() + np.isnan(y).sum()}")
print(f"Infinite values: {np.isinf(X).sum() + np.isinf(y).sum()}")
print(f"Chronological order: {np.all(np.diff(pattern_times) > np.timedelta64(0, 's'))}")

print(f"\nDataset saved: {OUTPUT_PATH}")
print("V1 dataset remains unchanged.")
