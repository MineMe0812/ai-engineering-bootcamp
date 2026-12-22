
import ccxt
import pandas as pd
import time

exchange = ccxt.binance({
    "enableRateLimit": True,
})

symbol = "BTC/USDT"
timeframe = "5m"

limit = 1000
target_candles = 105120
interval_ms = 5 * 60 * 1000

# First, fetch the latest candles
all_candles = exchange.fetch_ohlcv(
    symbol,
    timeframe=timeframe,
    limit=limit,
)

print(f"Initial candles: {len(all_candles)}")

# Fetch progressively older candles
while len(all_candles) < target_candles:

    remaining = target_candles - len(all_candles)
    request_limit = min(limit, remaining)

    # Find the oldest candle currently collected
    oldest_timestamp = min(
        candle[0] for candle in all_candles
    )

    # Request an earlier time range
    since = oldest_timestamp - (
        request_limit * interval_ms
    )

    older_candles = exchange.fetch_ohlcv(
        symbol,
        timeframe=timeframe,
        since=since,
        limit=request_limit,
    )

    # Keep only candles older than our existing data
    existing_timestamps = {
        candle[0] for candle in all_candles
    }

    older_candles = [
        candle for candle in older_candles
        if candle[0] not in existing_timestamps
        and candle[0] < oldest_timestamp
    ]

    if not older_candles:
        print("No older candles returned.")
        break

    all_candles.extend(older_candles)

    print(f"Collected: {len(all_candles)} candles")

    time.sleep(exchange.rateLimit / 1000)

# Remove duplicates and sort chronologically
unique_candles = {
    candle[0]: candle for candle in all_candles
}

all_candles = sorted(
    unique_candles.values(),
    key=lambda candle: candle[0],
)

df = pd.DataFrame(
    all_candles,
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

print("\nHistorical BTC data")
print("Total candles:", len(df))
print("First candle:", df["timestamp"].min())
print("Last candle:", df["timestamp"].max())

output_path = "data/btc_5m_historical.csv"

df.to_csv(output_path, index=False)

print(f"\nSaved to {output_path}")
