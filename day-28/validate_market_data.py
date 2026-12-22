
import ccxt
import pandas as pd

exchange = ccxt.binance()

candles = exchange.fetch_ohlcv(
    "BTC/USDT",
    timeframe="1h",
    limit=10
)

columns = [
    "timestamp", "open", "high",
    "low", "close", "volume"
]

df = pd.DataFrame(candles, columns=columns)

# Validate price relationships
valid_prices = (
    (df["high"] >= df["open"]) &
    (df["high"] >= df["close"]) &
    (df["high"] >= df["low"]) &
    (df["low"] <= df["open"]) &
    (df["low"] <= df["close"])
)

# Validate volume
valid_volume = df["volume"] >= 0

# Validate missing values
valid_data = df.notnull().all(axis=1)

print("Invalid price candles:", (~valid_prices).sum())
print("Invalid volume candles:", (~valid_volume).sum())
print("Rows with missing values:", (~valid_data).sum())

print("\nAll candles valid:",
      valid_prices.all() and
      valid_volume.all() and
      valid_data.all())
