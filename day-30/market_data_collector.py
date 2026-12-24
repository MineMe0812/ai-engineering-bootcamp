
import ccxt
import pandas as pd

import time
from datetime import datetime, timezone

seen_trade_ids = set()
# ==========================================
# 1. Exchange configuration
# ==========================================

exchange = ccxt.binance({
    "enableRateLimit": True
})

symbol = "BTC/USDT"

print("BTC Market Microstructure Collector")
print("=" * 50)
print("Exchange:", exchange.id)
print("Symbol:", symbol)
print("Collector initialized successfully.")


def collect_order_book_features():

    order_book = exchange.fetch_order_book(
        symbol,
        limit=10
    )

    bids = order_book["bids"]
    asks = order_book["asks"]

    best_bid = bids[0][0]
    best_ask = asks[0][0]

    bid_volume = sum(
        amount for price, amount in bids[:5]
    )

    ask_volume = sum(
        amount for price, amount in asks[:5]
    )

    spread = best_ask - best_bid
    mid_price = (best_bid + best_ask) / 2

    spread_bps = (
        spread / mid_price
    ) * 10000

    total_depth = bid_volume + ask_volume

    imbalance = (
        (bid_volume - ask_volume) / total_depth
        if total_depth > 0 else 0
    )

    return {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid_price": mid_price,
        "bid_ask_spread": spread,
        "spread_bps": spread_bps,
        "bid_volume": bid_volume,
        "ask_volume": ask_volume,
        "order_book_imbalance": imbalance
    }

def collect_trade_features():
    trades = exchange.fetch_trades(
        symbol,
        limit=1000
    )

    new_trades = []

    for trade in trades:
        trade_id = trade["id"]

        if trade_id not in seen_trade_ids:
            seen_trade_ids.add(trade_id)
            new_trades.append(trade)

    buy_volume = sum(
        trade["amount"]
        for trade in new_trades
        if trade["side"] == "buy"
    )

    sell_volume = sum(
        trade["amount"]
        for trade in new_trades
        if trade["side"] == "sell"
    )

    total_volume = buy_volume + sell_volume

    trade_imbalance = (
        (buy_volume - sell_volume) / total_volume
        if total_volume > 0
        else 0
    )

    trade_ids = [
        int(trade["id"])
        for trade in new_trades
    ]

    first_trade_id = min(trade_ids) if trade_ids else None
    last_trade_id = max(trade_ids) if trade_ids else None

    return {
        "buy_volume": buy_volume,
        "sell_volume": sell_volume,
        "total_trade_volume": total_volume,
        "trade_imbalance": trade_imbalance,
        "trade_count": len(new_trades),
        "first_trade_id": first_trade_id,
        "last_trade_id": last_trade_id,
    }

def collect_market_observation():

    order_features = collect_order_book_features()
    trade_features = collect_trade_features()

    observation = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        **order_features,
        **trade_features
    }

    return observation


def save_observation(observation):

    filename = "data/btc_microstructure.csv"

    df = pd.DataFrame([observation])

    df.to_csv(
        filename,
        mode="a",
        header=not pd.io.common.file_exists(filename),
        index=False
    )

    print(f"Observation saved to {filename}")




# ==========================================
# 6. Continuous collection
# ==========================================

COLLECTION_INTERVAL = 10
next_collection = time.monotonic()

print("\nStarting continuous collection...")
print("Press CTRL+C to stop.")
print("=" * 50)

while True:

    try:
        observation = collect_market_observation()

        save_observation(observation)

        print(
            f"[{observation['timestamp']}] "
            f"Bid: {observation['best_bid']:.2f} | "
            f"Ask: {observation['best_ask']:.2f} | "
            f"Spread: {observation['bid_ask_spread']:.5f} | "
            f"Spread bps: {observation['spread_bps']:.5f} | "
            f"Trades: {observation['trade_count']} | "
            f"Trade volume: {observation['total_trade_volume']:.6f} BTC | "
            f"Trade imbalance: {observation['trade_imbalance']:.4f} | "
            f"Mid: {observation['mid_price']:.2f}"
        )

        next_collection += COLLECTION_INTERVAL

        sleep_time = next_collection - time.monotonic()

        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            next_collection = time.monotonic()

    except KeyboardInterrupt:
        print("\nCollector stopped.")
        break

    except ccxt.NetworkError as error:
        print("Network error:", error)
        time.sleep(5)

    except ccxt.ExchangeError as error:
        print("Exchange error:", error)
        time.sleep(10)

    except Exception as error:
        print("Unexpected error:", error)
        time.sleep(5)
