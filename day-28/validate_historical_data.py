
import pandas as pd

df = pd.read_csv(
    "data/btc_5m_historical.csv",
    parse_dates=["timestamp"],
)

# 1. Check missing values
print("Missing values:")
print(df.isnull().sum())

# 2. Check duplicate timestamps
duplicates = df["timestamp"].duplicated().sum()
print("\nDuplicate timestamps:", duplicates)

# 3. Check chronological order
is_sorted = df["timestamp"].is_monotonic_increasing
print("Chronological order:", is_sorted)

# 4. Check candle prices
invalid_prices = (
    (df["high"] < df["low"]) |
    (df["high"] < df["open"]) |
    (df["high"] < df["close"]) |
    (df["low"] > df["open"]) |
    (df["low"] > df["close"]) |
    (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
).sum()

print("Invalid price candles:", invalid_prices)

# 5. Check volume
invalid_volume = (df["volume"] < 0).sum()
print("Invalid volume candles:", invalid_volume)

# 6. Check 5-minute timestamp gaps
time_differences = df["timestamp"].diff()

gaps = (
    time_differences > pd.Timedelta(minutes=5)
).sum()

print("Missing 5-minute intervals:", gaps)

print("\nValidation complete.")
