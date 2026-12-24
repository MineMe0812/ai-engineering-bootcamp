import pandas as pd

from database import SessionLocal
from market_models import MarketTrade


# ============================================================
# CONFIGURATION
# ============================================================

EXCHANGE_NAME = "binance"
SYMBOL = "BTC/USDT"

INTERVAL = "10s"


# ============================================================
# LOAD TRADES FROM POSTGRESQL
# ============================================================

def load_trades():

    with SessionLocal() as session:

        trades = (
            session.query(
                MarketTrade.timestamp,
                MarketTrade.price,
                MarketTrade.amount,
                MarketTrade.side
            )
            .filter(
                MarketTrade.exchange == EXCHANGE_NAME,
                MarketTrade.symbol == SYMBOL
            )
            .order_by(MarketTrade.timestamp)
            .all()
        )

    df = pd.DataFrame(
        trades,
        columns=[
            "timestamp",
            "price",
            "amount",
            "side"
        ]
    )

    if df.empty:
        raise ValueError("No trades found in PostgreSQL.")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    return df


# ============================================================
# PREPARE TRADE DATA
# ============================================================

def prepare_trades(df):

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

    df["interval"] = (
        df["timestamp"].dt.floor(INTERVAL)
    )

    return df


# ============================================================
# AGGREGATE MICROSTRUCTURE FEATURES
# ============================================================

def aggregate_features(df):

    features = (
        df.groupby("interval")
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

    # Volume-weighted average price.
    features["vwap"] = (
        features["total_trade_value"]
        / features["total_volume"]
    )

    # Buyer/seller volume imbalance.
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

    return features


# ============================================================
# SAVE DATASET
# ============================================================

def save_features(features):

    filename = "data/btc_trade_features_10s.csv"

    features.to_csv(
        filename,
        index=False
    )

    print("\nSaved dataset:", filename)

def validate_features(features):

    print("\nFEATURE VALIDATION")
    print("=" * 60)

    # 1. Check missing values.
    print(
        "Missing values:",
        features.isna().sum().sum()
    )

    # 2. Check volume accounting.
    volume_difference = (
        features["total_volume"]
        - features["buy_volume"]
        - features["sell_volume"]
    ).abs()

    print(
        "Volume accounting errors:",
        (volume_difference > 1e-9).sum()
    )

    # 3. Check imbalance range.
    invalid_imbalance = (
        (features["trade_imbalance"] < -1)
        | (features["trade_imbalance"] > 1)
    )

    print(
        "Invalid imbalance values:",
        invalid_imbalance.sum()
    )

    # 4. Check VWAP against traded price range.
    invalid_vwap = (
        (features["vwap"] < features["low_price"])
        | (features["vwap"] > features["high_price"])
    )

    print(
        "Invalid VWAP values:",
        invalid_vwap.sum()
    )

    # 5. Check chronological order.
    print(
        "Chronological order:",
        features["interval"].is_monotonic_increasing
    )

# ============================================================
# MAIN
# ============================================================

def main():

    print("Loading trades from PostgreSQL...")

    df = load_trades()

    print("Total trades:", len(df))

    df = prepare_trades(df)

    features = aggregate_features(df)

    validate_features(features)

    save_features(features)

    print("\n10-SECOND MICROSTRUCTURE DATASET")
    print("=" * 60)

    print("Total intervals:", len(features))

    print("\nFeature preview:")

    print(
        features[
            [
                "interval",
                "trade_count",
                "buy_volume",
                "sell_volume",
                "trade_imbalance",
                "vwap"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nFeature statistics:")

    print(
        features[
            [
                "trade_count",
                "total_volume",
                "trade_imbalance",
                "vwap"
            ]
        ].describe()
    )


if __name__ == "__main__":
    main()