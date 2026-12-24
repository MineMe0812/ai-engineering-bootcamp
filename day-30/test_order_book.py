
import ccxt
from datetime import datetime, timezone

exchange = ccxt.binance({
    "enableRateLimit": True
})

symbol = "BTC/USDT"
order_book = exchange.fetch_order_book(symbol, limit=10)

bids = order_book["bids"]
asks = order_book["asks"]

best_bid = bids[0][0]
best_ask = asks[0][0]

bid_volume = sum(amount for price, amount in bids[:5])
ask_volume = sum(amount for price, amount in asks[:5])

spread = best_ask - best_bid
mid_price = (best_bid + best_ask) / 2
spread_bps = (spread / mid_price) * 10000

imbalance = (
    (bid_volume - ask_volume)
    / (bid_volume + ask_volume)
)

print("BTC/USDT Market Microstructure")
print("=" * 50)

print(f"Best bid:          {best_bid:.2f}")
print(f"Best ask:          {best_ask:.2f}")
print(f"Mid price:         {mid_price:.2f}")
print(f"Spread:            {spread:.4f} USDT")
print(f"Spread:            {spread_bps:.4f} bps")
print(f"Top-5 bid volume:  {bid_volume:.6f} BTC")
print(f"Top-5 ask volume:  {ask_volume:.6f} BTC")
print(f"Order imbalance:   {imbalance:.4f}")

print(
    "Captured at:",
    datetime.now(timezone.utc).isoformat()
)
