import ccxt
import time

from datetime import datetime, timezone

from sqlalchemy.dialects.postgresql import insert

from database import SessionLocal
from market_models import OrderBookSnapshot


# ============================================================
# CONFIGURATION
# ============================================================

exchange = ccxt.binance({
    "enableRateLimit": True
})

EXCHANGE_NAME = "binance"
SYMBOL = "BTC/USDT"

POLL_INTERVAL = 1


# ============================================================
# COLLECT ORDER BOOK FEATURES
# ============================================================

def collect_order_book_features():

    order_book = exchange.fetch_order_book(
        SYMBOL,
        limit=10
    )

    bids = order_book["bids"]
    asks = order_book["asks"]

    if not bids or not asks:
        raise ValueError("Empty order book received.")

    best_bid = bids[0][0]
    best_ask = asks[0][0]

    if best_bid <= 0 or best_ask <= best_bid:
        raise ValueError("Invalid bid/ask prices.")

    bid_volume = sum(
        amount for price, amount in bids[:5]
    )

    ask_volume = sum(
        amount for price, amount in asks[:5]
    )

    mid_price = (best_bid + best_ask) / 2

    spread = best_ask - best_bid

    spread_bps = (
        spread / mid_price
    ) * 10000

    total_volume = bid_volume + ask_volume

    imbalance = (
        (bid_volume - ask_volume) / total_volume
        if total_volume > 0
        else 0
    )

    return {
        "exchange": EXCHANGE_NAME,
        "symbol": SYMBOL,

        "timestamp": datetime.now(timezone.utc),

        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid_price": mid_price,

        "bid_ask_spread": spread,
        "spread_bps": spread_bps,

        "bid_volume": bid_volume,
        "ask_volume": ask_volume,

        "order_book_imbalance": imbalance
    }


# ============================================================
# SAVE SNAPSHOT TO POSTGRESQL
# ============================================================

def save_snapshot(snapshot):

    with SessionLocal() as session:

        statement = insert(
            OrderBookSnapshot
        ).values(snapshot)

        try:

            session.execute(statement)
            session.commit()

        except Exception:

            session.rollback()
            raise


# ============================================================
# CONTINUOUS COLLECTION
# ============================================================

def main():

    print("=" * 60)
    print("BINANCE ORDER BOOK COLLECTOR")
    print("=" * 60)

    while True:

        try:

            snapshot = collect_order_book_features()

            save_snapshot(snapshot)

            print(
                f"Mid: {snapshot['mid_price']:.2f} | "
                f"Spread: {snapshot['spread_bps']:.4f} bps | "
                f"Imbalance: "
                f"{snapshot['order_book_imbalance']:.4f}"
            )

            time.sleep(POLL_INTERVAL)

        except ccxt.NetworkError as error:

            print("Network error:", error)
            time.sleep(5)

        except ccxt.ExchangeError as error:

            print("Exchange error:", error)
            time.sleep(5)

        except KeyboardInterrupt:

            print("\nOrder book collector stopped.")
            break


if __name__ == "__main__":
    main()