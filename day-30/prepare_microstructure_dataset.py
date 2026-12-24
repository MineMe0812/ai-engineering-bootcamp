
import os
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/btc_microstructure_labeled.csv"
OUTPUT_DIR = "data/splits"

HORIZONS = [10, 30, 60]

FEATURES = [
    "trade_count",
    "total_volume",
    "trade_imbalance",
    "order_book_imbalance",
    "spread_bps",
    "bid_volume",
    "ask_volume",
    "snapshot_age_seconds",
    "return_10s",
    "return_20s",
    "return_30s",
    "volatility_1m",
    "volume_change",
    "trade_count_change",
    "trade_book_difference",
]


# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================

def prepare_horizon(df, seconds, validation_start, test_start):

    target = f"target_{seconds}s"
    future_return = f"future_mid_return_{seconds}s"

    print("\n" + "=" * 60)
    print(f"PREPARING {seconds}-SECOND DATASET")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. VALID OBSERVATIONS
    # --------------------------------------------------------

    data = df.copy()

    data[target] = pd.to_numeric(
        data[target],
        errors="coerce"
    )

    data[future_return] = pd.to_numeric(
        data[future_return],
        errors="coerce"
    )

    # Keep binary labels only.
    # This excludes neutral and unavailable observations.
    data = data[
        data[target].isin([0, 1])
        & data[future_return].notna()
    ].copy()

    # Convert feature columns to numeric.
    for column in FEATURES:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # Exclude incomplete feature rows.
    data = data.dropna(
        subset=FEATURES
    ).copy()

    data = data.sort_values(
        "interval_end"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 2. PURGE TARGETS CROSSING SPLIT BOUNDARIES
    # --------------------------------------------------------

    data["target_end"] = (
        data["interval_end"]
        + pd.Timedelta(seconds=seconds)
    )

    train_mask = (
        (data["interval_end"] < validation_start)
        & (data["target_end"] < validation_start)
    )

    validation_mask = (
        (data["interval_end"] >= validation_start)
        & (data["interval_end"] < test_start)
        & (data["target_end"] < test_start)
    )

    test_mask = (
        data["interval_end"] >= test_start
    )

    train = data.loc[train_mask].copy()
    validation = data.loc[validation_mask].copy()
    test = data.loc[test_mask].copy()

    # --------------------------------------------------------
    # 3. SAVE ONLY MODEL INPUTS AND TARGET
    # --------------------------------------------------------

    columns = [
        "interval_end"
    ] + FEATURES + [target]

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    datasets = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    print(f"\nHorizon: {seconds}s")

    for name, dataset in datasets.items():

        output_file = os.path.join(
            OUTPUT_DIR,
            f"target_{seconds}s_{name}.csv"
        )

        dataset[columns].to_csv(
            output_file,
            index=False
        )

        total = len(dataset)

        if total > 0:
            up = int((dataset[target] == 1).sum())
            down = int((dataset[target] == 0).sum())

            baseline = max(up, down) / total

            print(f"\n{name.upper()}")
            print(f"Samples: {total:,}")
            print(f"UP: {up:,}")
            print(f"DOWN: {down:,}")
            print(f"Majority baseline: {baseline:.4f}")
            print(f"Saved: {output_file}")

        else:
            print(f"\nWARNING: {name} dataset is empty.")

    # --------------------------------------------------------
    # 4. VERIFY CHRONOLOGICAL SEPARATION
    # --------------------------------------------------------

    if not train.empty and not validation.empty:
        assert (
            train["target_end"].max()
            < validation_start
        )

    if not validation.empty and not test.empty:
        assert (
            validation["target_end"].max()
            < test_start
        )

    if not train.empty and not validation.empty:
        assert (
            train["interval_end"].max()
            < validation["interval_end"].min()
        )

    if not validation.empty and not test.empty:
        assert (
            validation["interval_end"].max()
            < test["interval_end"].min()
        )

    print("\nChronological separation: PASSED")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("MICROSTRUCTURE CHRONOLOGICAL DATA PREPARATION")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)

    df["interval_end"] = pd.to_datetime(
        df["interval_end"],
        utc=True
    )

    df = df.sort_values(
        "interval_end"
    ).reset_index(drop=True)

    missing_columns = [
        column
        for column in FEATURES
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {missing_columns}"
        )

    # Use timestamp boundaries based on the complete dataset.
    timestamps = df["interval_end"].drop_duplicates()

    validation_start = timestamps.iloc[
        int(len(timestamps) * 0.70)
    ]

    test_start = timestamps.iloc[
        int(len(timestamps) * 0.85)
    ]

    print(f"\nTotal observations: {len(df):,}")
    print(f"Validation starts: {validation_start}")
    print(f"Test starts:       {test_start}")

    for seconds in HORIZONS:

        prepare_horizon(
            df,
            seconds,
            validation_start,
            test_start
        )

    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
