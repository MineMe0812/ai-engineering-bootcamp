
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/btc_synchronized_microstructure.csv"
OUTPUT_FILE = "data/btc_microstructure_features.csv"

INTERVAL = pd.Timedelta(seconds=10)


# ============================================================
# EXACT TIMESTAMP CALCULATIONS
# ============================================================

def exact_past_return(df, indexed, column, seconds):
    """
    Calculate a historical return using an exact timestamp.

    Example:
    return_10s = current price / price exactly 10 seconds ago - 1
    """

    past_times = df["interval_end"] - pd.Timedelta(
        seconds=seconds
    )

    past_prices = past_times.map(indexed[column])

    return (
        df[column].to_numpy()
        / past_prices.to_numpy()
        - 1
    )


def exact_future_return(df, indexed, column, seconds):
    """
    Calculate a future return using an exact timestamp.

    Example:
    future_return_10s = price exactly 10 seconds later
                        / current price - 1
    """

    future_times = df["interval_end"] + pd.Timedelta(
        seconds=seconds
    )

    future_prices = future_times.map(indexed[column])

    return (
        future_prices.to_numpy()
        / df[column].to_numpy()
        - 1
    )


# ============================================================
# HISTORICAL VOLATILITY
# ============================================================

def calculate_volatility(df):
    """
    Calculate 1-minute volatility using six consecutive
    10-second returns.

    If a timestamp gap occurs, the rolling window resets.
    """

    valid_returns = df["return_10s"].notna()

    consecutive = (
        df["interval_end"].diff().eq(INTERVAL)
        & valid_returns
        & valid_returns.shift(1, fill_value=False)
    )

    # Start a new segment whenever continuity is broken.
    segments = (~consecutive).cumsum()

    volatility = (
        df.groupby(segments)["return_10s"]
        .transform(
            lambda values: values.rolling(
                window=6,
                min_periods=6
            ).std()
        )
    )

    return volatility


# ============================================================
# MAIN FEATURE ENGINEERING
# ============================================================

def build_features():

    print("=" * 60)
    print("BTC MICROSTRUCTURE FEATURE ENGINEERING")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    df = pd.read_csv(INPUT_FILE)

    print(f"\nLoaded observations: {len(df):,}")

    df["interval_end"] = pd.to_datetime(
        df["interval_end"],
        utc=True
    )

    # --------------------------------------------------------
    # 2. KEEP SYNCHRONIZED OBSERVATIONS
    # --------------------------------------------------------

    df["order_book_matched"] = (
        df["order_book_matched"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    df = df[
        df["order_book_matched"]
    ].copy()

    df = (
        df.sort_values("interval_end")
        .reset_index(drop=True)
    )

    print(
        f"Matched observations: {len(df):,}"
    )

    # --------------------------------------------------------
    # 3. CHECK TIMESTAMP INTEGRITY
    # --------------------------------------------------------

    if df["interval_end"].duplicated().any():
        raise ValueError(
            "Duplicate interval_end timestamps detected."
        )

    if not df["interval_end"].is_monotonic_increasing:
        raise ValueError(
            "Timestamps are not chronological."
        )

    # Create timestamp-indexed lookup table.
    indexed = df.set_index("interval_end")

    # --------------------------------------------------------
    # 4. HISTORICAL PRICE RETURNS
    # --------------------------------------------------------

    print("\nCalculating historical returns...")

    df["return_10s"] = exact_past_return(
        df, indexed, "close_price", 10
    )

    df["return_20s"] = exact_past_return(
        df, indexed, "close_price", 20
    )

    df["return_30s"] = exact_past_return(
        df, indexed, "close_price", 30
    )

    # --------------------------------------------------------
    # 5. HISTORICAL VOLATILITY
    # --------------------------------------------------------

    print("Calculating 1-minute volatility...")

    df["volatility_1m"] = calculate_volatility(df)

    # --------------------------------------------------------
    # 6. TRADING ACTIVITY CHANGES
    # --------------------------------------------------------

    print("Calculating trading activity changes...")

    previous_times = (
        df["interval_end"] - INTERVAL
    )

    previous_volume = previous_times.map(
        indexed["total_volume"]
    )

    previous_trade_count = previous_times.map(
        indexed["trade_count"]
    )

    # Only compare with the exact previous 10-second interval.
    df["volume_change"] = (
        df["total_volume"].to_numpy()
        / previous_volume.to_numpy()
        - 1
    )

    df["trade_count_change"] = (
        df["trade_count"].to_numpy()
        / previous_trade_count.to_numpy()
        - 1
    )

    # --------------------------------------------------------
    # 7. ORDER BOOK FEATURES
    # --------------------------------------------------------

    print("Calculating order book features...")

    df["book_pressure"] = (
        df["order_book_imbalance"]
    )

    df["trade_book_difference"] = (
        df["trade_imbalance"]
        - df["order_book_imbalance"]
    )

    # --------------------------------------------------------
    # 8. EXACT FUTURE RETURNS
    # --------------------------------------------------------

    print("Calculating exact future returns...")

    for seconds in [10, 30, 60]:

        df[f"future_return_{seconds}s"] = (
            exact_future_return(
                df,
                indexed,
                "close_price",
                seconds
            )
        )

        df[f"future_mid_return_{seconds}s"] = (
            exact_future_return(
                df,
                indexed,
                "mid_price",
                seconds
            )
        )

    # --------------------------------------------------------
    # 9. CLEAN INVALID VALUES
    # --------------------------------------------------------

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # --------------------------------------------------------
    # 10. SAVE DATASET
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 60)

    print(f"\nOutput file: {OUTPUT_FILE}")
    print(f"Total observations: {len(df):,}")

    # --------------------------------------------------------
    # 11. TIME GAP REPORT
    # --------------------------------------------------------

    print("\nTIMESTAMP GAPS")
    print("-" * 40)

    gaps = (
        df["interval_end"]
        .diff()
        .dt.total_seconds()
    )

    print(
        gaps.value_counts()
        .sort_index()
        .to_string()
    )

    # --------------------------------------------------------
    # 12. FUTURE LABEL COVERAGE REPORT
    # --------------------------------------------------------

    print("\nFUTURE RETURN COVERAGE")
    print("-" * 40)

    for column in [
        "future_mid_return_10s",
        "future_mid_return_30s",
        "future_mid_return_60s"
    ]:

        valid = df[column].notna().sum()

        print(
            f"{column}: {valid:,} / {len(df):,}"
        )

    # --------------------------------------------------------
    # 13. FEATURE MISSING VALUES
    # --------------------------------------------------------

    feature_columns = [
        "return_10s",
        "return_20s",
        "return_30s",
        "volatility_1m",
        "volume_change",
        "trade_count_change"
    ]

    print("\nFEATURE MISSING VALUES")
    print("-" * 40)

    print(
        df[feature_columns]
        .isna()
        .sum()
        .to_string()
    )

    print("\nFeature dataset saved successfully.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    build_features()
