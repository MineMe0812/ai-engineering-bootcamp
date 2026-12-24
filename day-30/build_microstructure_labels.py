
import pandas as pd
import numpy as np


INPUT_FILE = "data/btc_microstructure_features.csv"
OUTPUT_FILE = "data/btc_microstructure_labeled.csv"

HORIZONS = [10, 30, 60]


def build_labels():

    print("=" * 60)
    print("BTC MICROSTRUCTURE DIRECTIONAL LABELS")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)

    print(f"\nLoaded observations: {len(df):,}")

    for seconds in HORIZONS:

        source = f"future_mid_return_{seconds}s"
        target = f"target_{seconds}s"

        if source not in df.columns:
            raise ValueError(f"Missing column: {source}")

        future_return = pd.to_numeric(
            df[source],
            errors="coerce"
        )

        # UP = 1, DOWN = 0, unchanged/unavailable = NaN
        df[target] = np.nan

        df.loc[future_return > 0, target] = 1
        df.loc[future_return < 0, target] = 0

        print(f"\n{'-' * 45}")
        print(f"HORIZON: {seconds} seconds")
        print("-" * 45)

        up = (future_return > 0).sum()
        down = (future_return < 0).sum()
        neutral = (future_return == 0).sum()
        unavailable = future_return.isna().sum()

        valid = up + down

        print(f"UP:          {up:,}")
        print(f"DOWN:        {down:,}")
        print(f"NEUTRAL:     {neutral:,}")
        print(f"UNAVAILABLE: {unavailable:,}")
        print(f"VALID:       {valid:,}")

        if valid > 0:
            print(f"UP percentage:   {up / valid:.2%}")
            print(f"DOWN percentage: {down / valid:.2%}")

            majority = max(up, down) / valid

            print(f"Majority baseline: {majority:.4f}")

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 60)
    print("LABEL GENERATION COMPLETE")
    print("=" * 60)

    print(f"Output: {OUTPUT_FILE}")
    print(f"Observations: {len(df):,}")

    print("\nTARGET MISSING VALUES")

    for seconds in HORIZONS:
        column = f"target_{seconds}s"
        print(
            f"{column}: {df[column].isna().sum():,}"
        )

    print("\nSaved successfully.")


if __name__ == "__main__":
    build_labels()
