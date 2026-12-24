import pandas as pd

from sqlalchemy import select

from database import SessionLocal
from market_models import MarketTrade, OrderBookSnapshot


# ============================================================
# CONFIGURATION
# ============================================================

EXCHANGE = "binance"
SYMBOL = "BTC/USDT"

INTERVAL = "10s"
MAX_SNAPSHOT_AGE = "5s"


# ============================================================
# LOAD TRADES
# ============================================================

def load_trades():

    with SessionLocal() as session:

        statement = (
            select(
                MarketTrade.timestamp,
                MarketTrade.price,
                MarketTrade.amount,
                MarketTrade.side
            )
            .where(
                MarketTrade.exchange == EXCHANGE,
                MarketTrade.symbol == SYMBOL
            )
            .order_by(MarketTrade.timestamp)
        )

        rows = session.execute(statement).all()

    df = pd.DataFrame(
        rows,
        columns=[
            "timestamp",
            "price",
            "amount",
            "side"
        ]
    )

    if df.empty:
        raise ValueError("No market trades found.")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True
    )

    return df


# ============================================================
# LOAD ORDER BOOK SNAPSHOTS
# ============================================================

def load_order_book():

    with SessionLocal() as session:

        statement = (
            select(
                OrderBookSnapshot.timestamp,
                OrderBookSnapshot.best_bid,
                OrderBookSnapshot.best_ask,
                OrderBookSnapshot.mid_price,
                OrderBookSnapshot.bid_ask_spread,
                OrderBookSnapshot.spread_bps,
                OrderBookSnapshot.bid_volume,
                OrderBookSnapshot.ask_volume,
                OrderBookSnapshot.order_book_imbalance
            )
            .where(
                OrderBookSnapshot.exchange == EXCHANGE,
                OrderBookSnapshot.symbol == SYMBOL
            )
            .order_by(OrderBookSnapshot.timestamp)
        )

        rows = session.execute(statement).all()

    df = pd.DataFrame(
        rows,
        columns=[
            "snapshot_timestamp",
            "best_bid",
            "best_ask",
            "mid_price",
            "bid_ask_spread",
            "spread_bps",
            "bid_volume",
            "ask_volume",
            "order_book_imbalance"
        ]
    )

    if df.empty:
        raise ValueError("No order-book snapshots found.")

    df["snapshot_timestamp"] = pd.to_datetime(
        df["snapshot_timestamp"], utc=True
    )

    return df


# ============================================================
# BUILD TRADE FEATURES
# ============================================================

def build_trade_features(df):

    df = df.copy()

    df["buy_volume"] = (
        df["amount"].where(df["side"] == "buy", 0)
    )

    df["sell_volume"] = (
        df["amount"].where(df["side"] == "sell", 0)
    )

    df["trade_value"] = (
        df["price"] * df["amount"]
    )

    df["interval_start"] = (
        df["timestamp"].dt.floor(INTERVAL)
    )

    features = (
        df.groupby("interval_start")
        .agg(
            trade_count=("price", "count"),
            buy_volume=("buy_volume", "sum"),
            sell_volume=("sell_volume", "sum"),
            total_volume=("amount", "sum"),
            total_trade_value=("trade_value", "sum"),
            open_price=("price", "first"),
            high_price=("price", "max"),
            low_price=("price", "min"),
            close_price=("price", "last")
        )
        .reset_index()
    )

    features["vwap"] = (
        features["total_trade_value"]
        / features["total_volume"]
    )

    denominator = (
        features["buy_volume"]
        + features["sell_volume"]
    )

    features["trade_imbalance"] = (
        (
            features["buy_volume"]
            - features["sell_volume"]
        )
        / denominator.replace(0, float("nan"))
    )

    features["trade_imbalance"] = (
        features["trade_imbalance"].fillna(0)
    )

    features["interval_end"] = (
        features["interval_start"]
        + pd.Timedelta(INTERVAL)
    )

    return features


# ============================================================
# ALIGN ORDER BOOK WITH TRADE INTERVALS
# ============================================================

def synchronize_features(trade_features, order_book):

    trade_features = trade_features.sort_values(
        "interval_end"
    )

    order_book = order_book.sort_values(
        "snapshot_timestamp"
    )

    combined = pd.merge_asof(
        trade_features,
        order_book,
        left_on="interval_end",
        right_on="snapshot_timestamp",
        direction="backward",
        tolerance=pd.Timedelta(MAX_SNAPSHOT_AGE)
    )

    combined["snapshot_age_seconds"] = (
        combined["interval_end"]
        - combined["snapshot_timestamp"]
    ).dt.total_seconds()

    combined["order_book_matched"] = (
        combined["snapshot_timestamp"].notna()
    )

    return combined


# ============================================================
# VALIDATE DATASET
# ============================================================

def validate_dataset(df):

    print("\nSYNCHRONIZED DATASET VALIDATION")
    print("=" * 60)

    print("Total intervals:", len(df))

    print(
        "Matched order-book intervals:",
        int(df["order_book_matched"].sum())
    )

    print(
        "Unmatched intervals:",
        int((~df["order_book_matched"]).sum())
    )

    print(
        "Missing values in trade features:",
        df[
            [
                "trade_count",
                "buy_volume",
                "sell_volume",
                "total_volume",
                "vwap",
                "trade_imbalance"
            ]
        ].isna().sum().sum()
    )

    matched = df[df["order_book_matched"]]

    if not matched.empty:

        print(
            "Maximum snapshot age:",
            round(
                matched["snapshot_age_seconds"].max(),
                3
            ),
            "seconds"
        )

        print(
            "Invalid snapshot ages:",
            (
                (matched["snapshot_age_seconds"] < 0)
                | (matched["snapshot_age_seconds"] > 5)
            ).sum()
        )

    print(
        "Chronological order:",
        df["interval_end"].is_monotonic_increasing
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("Loading PostgreSQL data...")

    trades = load_trades()
    order_book = load_order_book()

    print("Trades loaded:", len(trades))
    print("Order-book snapshots loaded:", len(order_book))

    trade_features = build_trade_features(trades)

    combined = synchronize_features(
        trade_features,
        order_book
    )

    validate_dataset(combined)

    filename = "data/btc_synchronized_microstructure.csv"

    combined.to_csv(
        filename,
        index=False
    )

    print("\nSaved:", filename)

    print("\nDATASET PREVIEW")
    print("=" * 60)

    columns = [
        "interval_end",
        "trade_count",
        "total_volume",
        "trade_imbalance",
        "vwap",
        "spread_bps",
        "order_book_imbalance",
        "snapshot_age_seconds",
        "order_book_matched"
    ]

    print(
        combined[columns]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()