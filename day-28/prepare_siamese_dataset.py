
from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path("data/btc_pattern_dataset.npz")
OUTPUT_PATH = Path("data/btc_siamese_splits.npz")

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

# 60 candles for the input pattern + 12 candles
# for the longest future-return target.
GAP = 72


def main():
    data = np.load(DATA_PATH, allow_pickle=False)

    X = data["X"]
    y = data["y"]
    timestamps = pd.to_datetime(data["timestamps"], utc=True)

    total = len(X)

    print("Original dataset")
    print("=" * 50)
    print("Patterns:", total)
    print("Pattern shape:", X.shape)
    print("Future returns shape:", y.shape)

    # Chronological split boundaries
    train_boundary = int(total * TRAIN_RATIO)
    validation_boundary = int(
        total * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    # Remove samples around boundaries to prevent overlap
    train_indices = np.arange(0, train_boundary - GAP)

    validation_indices = np.arange(
        train_boundary,
        validation_boundary - GAP
    )

    test_indices = np.arange(
        validation_boundary,
        total
    )

    splits = {
        "Training": train_indices,
        "Validation": validation_indices,
        "Testing": test_indices,
    }

    print("\nChronological split")
    print("=" * 50)

    for name, indices in splits.items():
        start = timestamps[indices[0]]
        end = timestamps[indices[-1]]

        print(f"\n{name}")
        print("Samples:", len(indices))
        print("Start:", start)
        print("End:", end)

    # Verify chronological ordering and separation
    assert train_indices[-1] < validation_indices[0]
    assert validation_indices[-1] < test_indices[0]

    train_val_gap = (
        validation_indices[0] - train_indices[-1] - 1
    )
    val_test_gap = (
        test_indices[0] - validation_indices[-1] - 1
    )

    print("\nLeakage protection")
    print("=" * 50)
    print("Training-validation gap:", train_val_gap)
    print("Validation-testing gap:", val_test_gap)

    assert train_val_gap == GAP
    assert val_test_gap == GAP

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_PATH,
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
    )

    print("\nSaved splits:", OUTPUT_PATH)
    print("Dataset preparation complete.")


if __name__ == "__main__":
    main()
