import ccxt
from datetime import datetime, timezone

from sqlalchemy import cast, BigInteger
from sqlalchemy.dialects.postgresql import insert

from database import SessionLocal
from market_models import MarketTrade


# ============================================================
# CONFIGURATION
# ============================================================

exchange = ccxt.binance({
    "enableRateLimit": True
})

symbol = "BTC/USDT"
exchange_name = "binance"
BATCH_SIZE = 1000


# ============================================================
# GET LAST STORED TRADE ID
# ============================================================

def get_last_trade_id(session):
    last_trade = (
        session.query(MarketTrade)
        .filter(
            MarketTrade.exchange == exchange_name,
            MarketTrade.symbol == symbol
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
        if last_trade
        else None
    )


# ============================================================
# FETCH NEW TRADES WITH PAGINATION
# ============================================================

def fetch_new_trades(last_trade_id):
    all_trades = []

    while True:

        if last_trade_id is None:
            trades = exchange.fetch_trades(
                symbol,
                limit=BATCH_SIZE
            )
        else:
            trades = exchange.fetch_trades(
                symbol,
                limit=BATCH_SIZE,
                params={
                    "fromId": last_trade_id + 1
                }
            )

        if not trades:
            break

        trades = sorted(
            trades,
            key=lambda trade: int(trade["id"])
        )

        new_trades = [
            trade
            for trade in trades
            if last_trade_id is None
            or int(trade["id"]) > last_trade_id
        ]

        if not new_trades:
            break

        # Validate sequential aggregate trade IDs.
        expected_id = (
            last_trade_id + 1
            if last_trade_id is not None
            else int(new_trades[0]["id"])
        )

        for trade in new_trades:
            actual_id = int(trade["id"])

            if actual_id != expected_id:
                raise RuntimeError(
                    f"Trade ID gap detected! "
                    f"Expected {expected_id}, "
                    f"received {actual_id}"
                )

            expected_id += 1

        all_trades.extend(new_trades)

        last_trade_id = int(new_trades[-1]["id"])

        print(
            f"Fetched batch: {len(new_trades)} | "
            f"Latest ID: {last_trade_id}"
        )

        # A short batch indicates that we have caught up.
        if len(trades) < BATCH_SIZE:
            break

    return all_trades


# ============================================================
# SAVE TRADES TO POSTGRESQL
# ============================================================

def save_trades(session, trades):

    if not trades:
        return 0

    rows = []

    for trade in trades:

        rows.append({
            "exchange": exchange_name,
            "symbol": symbol,
            "trade_id": str(trade["id"]),

            "timestamp": datetime.fromtimestamp(
                trade["timestamp"] / 1000,
                tz=timezone.utc
            ),

            "price": trade["price"],
            "amount": trade["amount"],
            "side": trade["side"],
        })

    statement = insert(
        MarketTrade
    ).values(rows)

    statement = statement.on_conflict_do_nothing(
        constraint="uq_market_trade"
    )

    try:
        session.execute(statement)
        session.commit()

        # Do not rely on bulk-insert rowcount.
        return len(rows)

    except Exception:
        session.rollback()
        raise


# ============================================================
# MAIN
# ============================================================

def main():

    with SessionLocal() as session:

        last_trade_id = get_last_trade_id(session)

        print("=" * 60)
        print("BINANCE INCREMENTAL TRADE INGESTION")
        print("=" * 60)

        print("Symbol:", symbol)
        print("Last stored trade ID:", last_trade_id)

        trades = fetch_new_trades(last_trade_id)

        inserted = save_trades(
            session,
            trades
        )

        print("\nINGESTION SUMMARY")
        print("-" * 60)

        print("Fetched trades:", len(trades))
        print("Submitted to database:", inserted)

        if trades:
            print("First new trade ID:", trades[0]["id"])
            print("Last new trade ID:", trades[-1]["id"])

        else:
            print("No new trades available.")

        print("=" * 60)


if __name__ == "__main__":
    try:
        main()

    except ccxt.NetworkError as error:
        print("Network error:", error)

    except ccxt.ExchangeError as error:
        print("Exchange error:", error)

    except Exception as error:
        print("Unexpected error:", error)
        raise