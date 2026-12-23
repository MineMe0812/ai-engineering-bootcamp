
import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

DATA_PATH = "../day-28/data/btc_1m_historical.csv"

OUTPUT_PATH = "btc_lightgbm_dataset.csv"

HORIZONS = [5, 15, 30]


# ============================================================
# 2. Load historical BTC data
# ============================================================

print("Loading historical BTC data...")

df = pd.read_csv(DATA_PATH)

required_columns = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True,
)

df = df.sort_values("timestamp").reset_index(drop=True)

print("\nHistorical BTC data")
print("=" * 55)
print("Rows:", len(df))
print("First:", df["timestamp"].iloc[0])
print("Last:", df["timestamp"].iloc[-1])


# ============================================================
# 3. Validate historical data
# ============================================================

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values detected in raw data.")

if df["timestamp"].duplicated().any():
    raise ValueError("Duplicate timestamps detected.")

intervals = df["timestamp"].diff().dropna()

if not (
    intervals == pd.Timedelta(minutes=1)
).all():
    raise ValueError(
        "Missing or irregular 1-minute intervals detected."
    )

price_columns = ["open", "high", "low", "close"]

if (df[price_columns] <= 0).any().any():
    raise ValueError("Invalid price values detected.")

if (df["volume"] < 0).any():
    raise ValueError("Negative volume detected.")

invalid_candles = (
    (df["high"] < df["low"])
    | (df["high"] < df["open"])
    | (df["high"] < df["close"])
    | (df["low"] > df["open"])
    | (df["low"] > df["close"])
)

if invalid_candles.any():
    raise ValueError("Invalid OHLC candle relationships detected.")

print("\nRaw data validation successful!")


# ============================================================
# 4. Remove currently forming candle
# ============================================================

now = pd.Timestamp.now(tz="UTC")

current_minute = now.floor("min")

df = df[
    df["timestamp"] < current_minute
].copy()

df = df.reset_index(drop=True)

print("\nAfter removing incomplete current candle")
print("Rows:", len(df))
print("Last timestamp:", df["timestamp"].iloc[-1])


# ============================================================
# 5. Feature engineering
# ============================================================

print("\nCreating market features...")

# Price returns
df["return_1m"] = df["close"].pct_change(1)

df["return_5m"] = df["close"].pct_change(5)

df["return_15m"] = df["close"].pct_change(15)

df["return_60m"] = df["close"].pct_change(60)


# Rolling volatility
df["volatility_15m"] = (
    df["return_1m"]
    .rolling(window=15)
    .std()
)

df["volatility_60m"] = (
    df["return_1m"]
    .rolling(window=60)
    .std()
)


# Volume features
df["volume_mean_60m"] = (
    df["volume"]
    .rolling(window=60)
    .mean()
)

df["volume_ratio"] = (
    df["volume"]
    / df["volume_mean_60m"].replace(0, np.nan)
)


# Candle features
df["high_low_range"] = (
    (df["high"] - df["low"])
    / df["close"]
)

candle_range = (
    df["high"] - df["low"]
).replace(0, np.nan)

df["close_position"] = (
    (df["close"] - df["low"])
    / candle_range
)


# ============================================================
# 6. Future returns and targets
# ============================================================

print("Creating prediction targets...")

for horizon in HORIZONS:

    return_column = f"future_return_{horizon}m"

    target_column = f"target_{horizon}m"

    # Future return relative to current close.
    df[return_column] = (
        df["close"].shift(-horizon)
        / df["close"]
        - 1
    )

    # 1 = UP
    # 0 = DOWN or unchanged
    # NaN = Future outcome unavailable
    df[target_column] = (
        df[return_column] > 0
    ).astype(float)

    df.loc[
        df[return_column].isna(),
        target_column
    ] = np.nan


# ============================================================
# 7. Define model features and targets
# ============================================================

feature_columns = [
    "return_1m",
    "return_5m",
    "return_15m",
    "return_60m",
    "volatility_15m",
    "volatility_60m",
    "volume_ratio",
    "high_low_range",
    "close_position",
]

target_columns = [
    f"target_{horizon}m"
    for horizon in HORIZONS
]

future_return_columns = [
    f"future_return_{horizon}m"
    for horizon in HORIZONS
]


# ============================================================
# 8. Remove unavailable or invalid rows
# ============================================================

print("\nCleaning dataset...")

df = df.replace(
    [np.inf, -np.inf],
    np.nan,
)

required_model_columns = (
    feature_columns
    + target_columns
    + future_return_columns
)

before_cleaning = len(df)

df = df.dropna(
    subset=required_model_columns
).copy()

after_cleaning = len(df)

print("Rows before cleaning:", before_cleaning)
print("Rows after cleaning:", after_cleaning)
print("Rows removed:", before_cleaning - after_cleaning)


# ============================================================
# 9. Verify targets
# ============================================================

print("\nTarget distributions")
print("=" * 55)

for target in target_columns:

    print(f"\n{target}")

    counts = df[target].value_counts().sort_index()

    for label, count in counts.items():

        direction = (
            "DOWN"
            if label == 0
            else "UP"
        )

        percentage = count / len(df) * 100

        print(
            f"{direction}: {count:,} "
            f"({percentage:.2f}%)"
        )

    if not df[target].isin([0.0, 1.0]).all():
        raise ValueError(
            f"Invalid labels detected in {target}"
        )


# ============================================================
# 10. Verify feature quality
# ============================================================

print("\nFeature validation")
print("=" * 55)

for column in feature_columns:

    if not np.isfinite(df[column]).all():
        raise ValueError(
            f"Invalid feature values in {column}"
        )

    print(
        f"{column}: "
        f"min={df[column].min():.8f}, "
        f"max={df[column].max():.8f}"
    )


# ============================================================
# 11. Save final dataset
# ============================================================

output_columns = [
    "timestamp",
    "close",
] + feature_columns + future_return_columns + target_columns

df[output_columns].to_csv(
    OUTPUT_PATH,
    index=False,
)

print("\n" + "=" * 55)
print("DATASET PREPARATION COMPLETE")
print("=" * 55)

print("Total rows:", len(df))
print("Total features:", len(feature_columns))
print("Prediction horizons:", HORIZONS)

print("\nSaved:", OUTPUT_PATH)

print("\nFinal dataset sample:")

print(
    df[
        ["timestamp", "close"]
        + target_columns
    ].tail()
)
