import ccxt

exchange = ccxt.binance({
    "enableRateLimit": True
})

symbol = "BTC/USDT"

# Fetch an initial batch
trades = exchange.fetch_trades(
    symbol,
    limit=100
)

if not trades:
    raise RuntimeError("No trades returned")

last_id = int(trades[-1]["id"])

print("Initial batch:", len(trades))
print("Last trade ID:", last_id)

# Fetch the next batch starting after the last ID
next_trades = exchange.fetch_trades(
    symbol,
    limit=100,
    params={
        "fromId": last_id + 1
    }
)

print("\nNext batch:", len(next_trades))

if next_trades:
    print("First new ID:", next_trades[0]["id"])
    print("Last new ID:", next_trades[-1]["id"])

    expected_id = last_id + 1
    actual_id = int(next_trades[0]["id"])

    print("Expected first ID:", expected_id)
    print("IDs start correctly:", actual_id == expected_id)