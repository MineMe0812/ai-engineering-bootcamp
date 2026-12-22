
import pandas as pd

from pathlib import Path
from sqlalchemy import select

from database import SessionLocal
from market_models import OHLCVCandle


# 1. Load BTC 5-minute candles
with SessionLocal() as session:

    statement = (
        select(OHLCVCandle)
        .where(
            OHLCVCandle.symbol == "BTC/USDT",
            OHLCVCandle.timeframe == "5m",
            OHLCVCandle.exchange == "binance",
        )
        .order_by(OHLCVCandle.timestamp)
    )

    candles = session.scalars(statement).all()

    data = [
        {
            "timestamp": candle.timestamp,
            "open": candle.open,
            "high": candle.high,
            "low": candle.low,
            "close": candle.close,
            "volume": candle.volume,
        }
        for candle in candles
    ]


df = pd.DataFrame(data)

# 2. Calculate features
df["price_return"] = df["close"].pct_change()

df["volatility_3h"] = (
    df["price_return"]
    .rolling(window=36)
    .std()
)

df["sma_12"] = (
    df["close"]
    .rolling(window=12)
    .mean()
)

df["sma_36"] = (
    df["close"]
    .rolling(window=36)
    .mean()
)

# 3. Create next-candle target
df["next_close"] = df["close"].shift(-1)

df["target"] = (
    df["next_close"] > df["close"]
).astype(int)

# 4. Remove missing values
df = df.dropna().copy()

# 5. Save features
output_path = Path("data/btc_5m_features.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

# 6. Display results
print("BTC 5-minute features")
print("Total rows:", len(df))

print("\nTarget distribution:")
print(df["target"].value_counts())

feature_columns = [
    "volume",
    "price_return",
    "volatility_3h",
    "sma_12",
    "sma_36",
]

print("\nFeature columns:")
print(feature_columns)

print("\nMissing values:")
print(df[feature_columns + ["target"]].isnull().sum())

print("\nPreview:")
print(df.head())
