
import ccxt
from datetime import datetime, timezone

exchange = ccxt.binance({
    "enableRateLimit": True
})

symbol = "BTC/USDT"
trades = exchange.fetch_trades(symbol, limit=100)

buy_volume = 0.0
sell_volume = 0.0

for trade in trades:
    if trade["side"] == "buy":
        buy_volume += trade["amount"]
    elif trade["side"] == "sell":
        sell_volume += trade["amount"]

total_volume = buy_volume + sell_volume

trade_imbalance = (
    (buy_volume - sell_volume) / total_volume
    if total_volume > 0 else 0
)

print("BTC/USDT Trade Flow")
print("=" * 50)

print(f"Trades: {len(trades)}")
print(f"Buy volume: {buy_volume:.6f} BTC")
print(f"Sell volume: {sell_volume:.6f} BTC")
print(f"Total volume: {total_volume:.6f} BTC")
print(f"Trade imbalance: {trade_imbalance:.4f}")

print(
    "Captured at:",
    datetime.now(timezone.utc).isoformat()
)
