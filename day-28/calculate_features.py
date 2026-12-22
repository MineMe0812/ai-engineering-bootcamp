import pandas as pd
from sqlalchemy import select

from database import SessionLocal
from market_models import OHLCVCandle


with SessionLocal() as session:
    statement = (
        select(OHLCVCandle)
        .where(
            OHLCVCandle.symbol == "BTC/USDT"
        )
        .order_by(
            OHLCVCandle.symbol,
            OHLCVCandle.timestamp
        )
    )

    candles = session.scalars(statement).all()

    data = [
        {
            "symbol": candle.symbol,
            "timestamp": candle.timestamp,
            "close": candle.close,
            "volume": candle.volume,
        }
        for candle in candles
    ]


df = pd.DataFrame(data)

df["price_return"] = (
    df.groupby("symbol")["close"]
    .pct_change()
)

df["volatility_3h"] = (
    df.groupby("symbol")["price_return"]
    .transform(
        lambda series: series.rolling(window=3).std()
    )
)

df["sma_3"] = (
    df.groupby("symbol")["close"]
    .transform(lambda series: series.rolling(window=3).mean())
)

df["sma_5"] = (
    df.groupby("symbol")["close"]
    .transform(lambda series: series.rolling(window=5).mean())
)

df["next_close"] = (
    df.groupby("symbol")["close"].shift(-1)
)

df["target"] = (
    df["next_close"] > df["close"]
).astype(int)

df = df.dropna().copy()

from pathlib import Path

output_path = Path("data/market_features.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

feature_columns = [
    "volume",
    "price_return",
    "volatility_3h",
    "sma_3",
    "sma_5",
]

X = df[feature_columns]
y = df["target"]


# Sort chronologically and keep assets from the same hour together
df = df.sort_values(
    ["timestamp", "symbol"]
).reset_index(drop=True)

# Split by unique timestamps, not individual rows
timestamps = sorted(df["timestamp"].unique())

train_end = int(len(timestamps) * 0.70)
val_end = int(len(timestamps) * 0.85)

train_times = timestamps[:train_end]
val_times = timestamps[train_end:val_end]
test_times = timestamps[val_end:]

# Create datasets
train_df = df[df["timestamp"].isin(train_times)].copy()
val_df = df[df["timestamp"].isin(val_times)].copy()
test_df = df[df["timestamp"].isin(test_times)].copy()

# Separate features and targets
X_train = train_df[feature_columns]
y_train = train_df["target"]

X_val = val_df[feature_columns]
y_val = val_df["target"]

X_test = test_df[feature_columns]
y_test = test_df["target"]

# Display results
print("\nDataset split:")
print(f"Training:   {len(X_train)} rows")
print(f"Validation: {len(X_val)} rows")
print(f"Testing:    {len(X_test)} rows")

print("\nTimestamp ranges:")
print(f"Train: {train_times[0]} -> {train_times[-1]}")
print(f"Val:   {val_times[0]} -> {val_times[-1]}")
print(f"Test:  {test_times[0]} -> {test_times[-1]}")

print("\nAsset distribution:")
for name, dataset in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df),
]:
    print(f"\n{name}:")
    print(dataset["symbol"].value_counts().sort_index())
