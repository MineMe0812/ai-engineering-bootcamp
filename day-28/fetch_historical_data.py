
import ccxt
import pandas as pd
import time

exchange = ccxt.binance({
    "enableRateLimit": True,
})

# ============================================================
# Configuration
# ============================================================

symbol = "BTC/USDT"
timeframe = "1m"

limit = 1000
target_candles = 525600

interval_ms = 60 * 1000

output_path = "data/btc_1m_historical.csv"


# ============================================================
# Fetch latest candles
# ============================================================

all_candles = exchange.fetch_ohlcv(
    symbol,
    timeframe=timeframe,
    limit=limit,
)

print(f"Initial candles: {len(all_candles)}")


# ============================================================
# Fetch progressively older candles
# ============================================================

while len(all_candles) < target_candles:

    remaining = target_candles - len(all_candles)
    request_limit = min(limit, remaining)

    oldest_timestamp = min(
        candle[0] for candle in all_candles
    )

    since = oldest_timestamp - (
        request_limit * interval_ms
    )

    older_candles = exchange.fetch_ohlcv(
        symbol,
        timeframe=timeframe,
        since=since,
        limit=request_limit,
    )

    older_candles = [
        candle for candle in older_candles
        if candle[0] < oldest_timestamp
    ]

    if not older_candles:
        print("No older candles returned.")
        break

    all_candles.extend(older_candles)

    print(
        f"Collected: {len(all_candles):,} / "
        f"{target_candles:,}"
    )

    time.sleep(exchange.rateLimit / 1000)


# ============================================================
# Deduplicate and sort
# ============================================================

unique_candles = {
    candle[0]: candle
    for candle in all_candles
}

all_candles = sorted(
    unique_candles.values(),
    key=lambda candle: candle[0],
)

# Keep only the requested number of candles.
all_candles = all_candles[-target_candles:]


# ============================================================
# Convert to DataFrame
# ============================================================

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

# Exclude an incomplete latest candle.
latest_closed_minute = pd.Timestamp.now(
    tz="UTC"
).floor("min")

df = df[
    df["timestamp"] < latest_closed_minute
].copy()

df = df.reset_index(drop=True)


# ============================================================
# Validate timestamps
# ============================================================

intervals = df["timestamp"].diff().dropna()

missing_intervals = (
    intervals != pd.Timedelta(minutes=1)
).sum()

print("\nHistorical BTC 1m data")
print("=" * 60)

print("Total candles:", len(df))
print("First candle:", df["timestamp"].min())
print("Last candle:", df["timestamp"].max())
print("Missing intervals:", missing_intervals)
print("Duplicate timestamps:", df["timestamp"].duplicated().sum())


# ============================================================
# Save
# ============================================================

df.to_csv(
    output_path,
    index=False
)

print(f"\nSaved to {output_path}")
