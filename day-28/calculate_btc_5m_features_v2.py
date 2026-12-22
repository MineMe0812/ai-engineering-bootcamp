import pandas as pd
from sqlalchemy import select

from database import SessionLocal
from market_models import OHLCVCandle

session = SessionLocal()

try:
    statement = (
        select(OHLCVCandle)
        .where(
            OHLCVCandle.symbol == "BTC/USDT",
            OHLCVCandle.timeframe == "5m",
            OHLCVCandle.exchange == "binance",
        )
        .order_by(OHLCVCandle.timestamp)
    )

    rows = session.execute(statement).scalars().all()

    df = pd.DataFrame([
        {
            "timestamp": row.timestamp,
            "close": row.close,
            "volume": row.volume,
        }
        for row in rows
    ])

finally:
    session.close()

# Returns and volatility
df["price_return"] = df["close"].pct_change()

df["volatility_3h"] = (
    df["price_return"].rolling(36).std()
)

# Relative moving-average distances
sma_12 = df["close"].rolling(12).mean()
sma_36 = df["close"].rolling(36).mean()

df["sma_12_distance"] = df["close"] / sma_12 - 1
df["sma_36_distance"] = df["close"] / sma_36 - 1

# Relative volume
volume_average = df["volume"].rolling(36).mean()

df["volume_ratio"] = df["volume"] / volume_average

# Target: next candle direction
df["next_close"] = df["close"].shift(-1)

df["target"] = (
    df["next_close"] > df["close"]
).astype(int)

df = df.dropna().copy()

df.to_csv(
    "data/btc_5m_features_v2.csv",
    index=False
)

print("V2 feature dataset created")
print("Rows:", len(df))

print("\nFeature columns:")
print([
    "volume_ratio",
    "price_return",
    "volatility_3h",
    "sma_12_distance",
    "sma_36_distance",
])

print("\nTarget distribution:")
print(df["target"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())