
import pandas as pd
import numpy as np

# Load historical BTC data
df = pd.read_csv(
    "data/btc_5m_historical.csv",
    parse_dates=["timestamp"]
)

df = df.sort_values("timestamp").reset_index(drop=True)


# ==========================================
# V2 BASE FEATURES
# ==========================================

df["price_return"] = df["close"].pct_change()

df["volatility_3h"] = (
    df["price_return"].rolling(window=36).std()
)

df["sma_12"] = (
    df["close"].rolling(window=12).mean()
)

df["sma_36"] = (
    df["close"].rolling(window=36).mean()
)

df["sma_12_distance"] = (
    df["close"] / df["sma_12"] - 1
)

df["sma_36_distance"] = (
    df["close"] / df["sma_36"] - 1
)

df["volume_mean_36"] = (
    df["volume"].rolling(window=36).mean()
)

df["volume_ratio"] = (
    df["volume"] / df["volume_mean_36"]
)

print("\nV2 base features calculated")


# ==========================================
# RSI FEATURE
# ==========================================

delta = df["close"].diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.ewm(
    alpha=1 / 14,
    min_periods=14,
    adjust=False
).mean()

avg_loss = loss.ewm(
    alpha=1 / 14,
    min_periods=14,
    adjust=False
).mean()

rs = avg_gain / avg_loss.replace(0, np.nan)

df["rsi_14"] = 100 - (
    100 / (1 + rs)
)

# Handle periods with gains but no losses
df.loc[
    (avg_loss == 0) & (avg_gain > 0),
    "rsi_14"
] = 100

# Handle periods with neither gains nor losses
df.loc[
    (avg_loss == 0) & (avg_gain == 0),
    "rsi_14"
] = 50


# ==========================================
# EMA FEATURES
# ==========================================

df["ema_12"] = df["close"].ewm(
    span=12,
    adjust=False
).mean()

df["ema_26"] = df["close"].ewm(
    span=26,
    adjust=False
).mean()

# Relative distances
df["ema_12_distance"] = (
    df["close"] / df["ema_12"] - 1
)

df["ema_26_distance"] = (
    df["close"] / df["ema_26"] - 1
)


# ==========================================
# MACD FEATURES
# ==========================================

macd_line = df["ema_12"] - df["ema_26"]

signal_line = macd_line.ewm(
    span=9,
    adjust=False
).mean()

macd_histogram = macd_line - signal_line

# Normalize by close price
df["macd_normalized"] = (
    macd_line / df["close"]
)

df["macd_signal_normalized"] = (
    signal_line / df["close"]
)

df["macd_histogram_normalized"] = (
    macd_histogram / df["close"]
)


# ==========================================
# ATR FEATURE
# ==========================================

previous_close = df["close"].shift(1)

true_range = pd.concat(
    [
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ],
    axis=1
).max(axis=1)

df["atr_14"] = true_range.ewm(
    alpha=1 / 14,
    min_periods=14,
    adjust=False
).mean()

# Normalize ATR
df["atr_14_normalized"] = (
    df["atr_14"] / df["close"]
)

print("\nATR feature calculated")

print(
    df[
        [
            "timestamp",
            "close",
            "atr_14",
            "atr_14_normalized"
        ]
    ].tail(10)
)


# ==========================================
# V3 FEATURE DATASET
# ==========================================

FEATURE_COLUMNS = [
    # V2 features
    "volume_ratio",
    "price_return",
    "volatility_3h",
    "sma_12_distance",
    "sma_36_distance",

    # V3 features
    "rsi_14",
    "ema_12_distance",
    "ema_26_distance",
    "macd_normalized",
    "macd_signal_normalized",
    "macd_histogram_normalized",
    "atr_14_normalized",
]

# Create target: next candle closes higher
df["next_close"] = df["close"].shift(-1)

df["target"] = (
    df["next_close"] > df["close"]
).astype(int)

# Keep required columns
dataset = df[
    ["timestamp", "close", "next_close", "target"]
    + FEATURE_COLUMNS
].copy()

# Remove rows with missing values
dataset = dataset.dropna().copy()

# Remove final row because it has no next candle
dataset = dataset.iloc[:-1].copy()

# Save V3 dataset
dataset.to_csv(
    "data/btc_5m_features_v3.csv",
    index=False
)

print("\nV3 feature dataset created")
print("Rows:", len(dataset))

print("\nFeature columns:")
print(FEATURE_COLUMNS)

print("\nTarget distribution:")
print(dataset["target"].value_counts().sort_index())

print("\nMissing values:")
print(dataset.isnull().sum())

print("\nLatest rows:")
print(dataset.tail())

