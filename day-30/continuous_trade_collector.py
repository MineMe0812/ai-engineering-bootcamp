import ccxt
import time
import logging

from datetime import datetime, timezone

from sqlalchemy import cast, BigInteger
from sqlalchemy.dialects.postgresql import insert

from database import SessionLocal
from market_models import MarketTrade


# ============================================================
# CONFIGURATION
# ============================================================

logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

exchange = ccxt.binance({
    "enableRateLimit": True
})

EXCHANGE_NAME = "binance"
SYMBOL = "BTC/USDT"

BATCH_SIZE = 1000
POLL_INTERVAL = 1
RETRY_INTERVAL = 5


# ============================================================
# DATABASE CURSOR
# ============================================================

def get_last_trade_id(session):

    last_trade = (
        session.query(MarketTrade)
        .filter(
            MarketTrade.exchange == EXCHANGE_NAME,
            MarketTrade.symbol == SYMBOL
        )
        .order_by(
            cast(
                MarketTrade.trade_id,
                BigInteger
            ).desc()
        )
        .first()
    )

    return (
        int(last_trade.trade_id)
        if last_trade else None
    )


# ============================================================
# FETCH ONE BATCH
# ============================================================

def fetch_trade_batch(from_id=None):

    params = {}

    if from_id is not None:
        params["fromId"] = from_id

    trades = exchange.fetch_trades(
        SYMBOL,
        limit=BATCH_SIZE,
        params=params
    )

    return sorted(
        trades,
        key=lambda trade: int(trade["id"])
    )


# ============================================================
# FETCH AND RECOVER MISSING TRADES
# ============================================================

def fetch_new_trades(last_trade_id):

    all_trades = []
    cursor = last_trade_id

    while True:

        requested_id = (
            cursor + 1
            if cursor is not None
            else None
        )

        trades = fetch_trade_batch(requested_id)

        if not trades:
            break

        new_trades = [
            trade for trade in trades
            if cursor is None
            or int(trade["id"]) > cursor
        ]

        if not new_trades:
            break

        for trade in new_trades:

            actual_id = int(trade["id"])

            if cursor is not None:

                expected_id = cursor + 1

                if actual_id != expected_id:

                    raise RuntimeError(
                        f"Unrecovered trade gap! "
                        f"Expected {expected_id}, "
                        f"received {actual_id}"
                    )

            all_trades.append(trade)
            cursor = actual_id

        print(
            f"Fetched: {len(new_trades)} | "
            f"Latest ID: {cursor}"
        )

        if len(trades) < BATCH_SIZE:
            break

    return all_trades


# ============================================================
# SAVE TO POSTGRESQL
# ============================================================

def save_trades(session, trades):

    if not trades:
        return 0

    rows = []

    for trade in trades:
        rows.append({
            "exchange": EXCHANGE_NAME,
            "symbol": SYMBOL,
            "trade_id": str(trade["id"]),
            "timestamp": datetime.fromtimestamp(
                trade["timestamp"] / 1000,
                tz=timezone.utc
            ),
            "price": trade["price"],
            "amount": trade["amount"],
            "side": trade["side"]
        })

    batch_size = 500
    total_inserted = 0

    for start in range(0, len(rows), batch_size):

        batch = rows[start:start + batch_size]

        try:
            statement = insert(MarketTrade).values(batch)

            statement = statement.on_conflict_do_nothing(
                constraint="uq_market_trade"
            )

            result = session.execute(
                statement.returning(MarketTrade.trade_id)
            )

            inserted_count = len(result.fetchall())

            session.commit()

            total_inserted += inserted_count

            print(
                f"Database batch saved: "
                f"{inserted_count} | "
                f"Total inserted: {total_inserted}"
            )

        except Exception:
            session.rollback()
            raise

    return total_inserted

# ============================================================
# CONTINUOUS COLLECTOR
# ============================================================

def main():

    print("=" * 60)
    print("CONTINUOUS BTC TRADE COLLECTOR")
    print("=" * 60)

    print("Exchange:", EXCHANGE_NAME)
    print("Symbol:", SYMBOL)

    while True:

        try:

            with SessionLocal() as session:

                last_trade_id = get_last_trade_id(session)

                trades = fetch_new_trades(last_trade_id)

                if trades:

                    inserted = save_trades(
                        session,
                        trades
                    )

                    print(
                        f"Inserted: {inserted} | "
                        f"First ID: {trades[0]['id']} | "
                        f"Last ID: {trades[-1]['id']}"
                    )

                else:

                    print("No new trades.")

            time.sleep(POLL_INTERVAL)

        except ccxt.NetworkError as error:

            print("Network error:", error)
            time.sleep(RETRY_INTERVAL)

        except ccxt.ExchangeError as error:

            print("Exchange error:", error)
            time.sleep(RETRY_INTERVAL)

        except RuntimeError as error:

            print("TRADE DATA WARNING:", error)
            print("Will retry without advancing the database cursor.")
            time.sleep(RETRY_INTERVAL)

        except KeyboardInterrupt:

            print("\nCollector stopped safely.")
            break

        except Exception as error:

            logging.exception("Unexpected collector error")
            time.sleep(RETRY_INTERVAL)

if __name__ == "__main__":
    main()