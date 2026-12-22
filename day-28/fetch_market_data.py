
import ccxt
import pandas as pd
from datetime import datetime, timezone

exchange = ccxt.binance({
    "enableRateLimit": True,
})

symbol = "BTC/USDT"
timeframe = "5m"
limit = 1000

candles = exchange.fetch_ohlcv(
    symbol,
    timeframe=timeframe,
    limit=limit,
)

df = pd.DataFrame(
    candles,
    columns=[
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ],
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    unit="ms",
    utc=True,
)

print("BTC 5-minute market data")
print(df.head())
print("\nLast candles:")
print(df.tail())

print("\nTotal candles:", len(df))
print("First candle:", df["timestamp"].min())
print("Last candle:", df["timestamp"].max())
