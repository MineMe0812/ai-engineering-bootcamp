
import ccxt
import pandas as pd

exchange = ccxt.binance()

candles = exchange.fetch_ohlcv(
    symbol="BTC/USDT",
    timeframe="1h",
    limit=10
)

columns = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume"
]

df = pd.DataFrame(candles, columns=columns)

# Convert Unix milliseconds to UTC datetime
df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    unit="ms",
    utc=True
)

print(df)
print("\nData information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())
