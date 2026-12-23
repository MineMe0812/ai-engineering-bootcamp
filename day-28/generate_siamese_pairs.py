
from pathlib import Path

import numpy as np


DATA_PATH = Path("data/btc_pattern_dataset.npz")
SPLITS_PATH = Path("data/btc_siamese_splits.npz")
OUTPUT_PATH = Path("data/btc_siamese_pairs.npz")

RANDOM_SEED = 42

PAIRS_PER_CLASS = 20_000
CANDIDATE_MULTIPLIER = 10

# Use the 60-minute future return.
TARGET_HORIZON_INDEX = 2


def sample_candidate_pairs(size, count, rng):
    """Generate random pairs of distinct sample indices."""

    left = rng.integers(0, size, size=count)
    right = rng.integers(0, size - 1, size=count)

    # Ensure left and right are different.
    right += (right >= left)

    return np.column_stack((left, right))


def estimate_thresholds(train_returns, rng):
    """Estimate similarity thresholds using training data only."""

    candidate_count = 500_000

    pairs = sample_candidate_pairs(
        len(train_returns),
        candidate_count,
        rng
    )

    separated = (
        np.abs(pairs[:, 0] - pairs[:, 1]) >= 72
    )

    pairs = pairs[separated]

    differences = np.abs(
        train_returns[pairs[:, 0]]
        - train_returns[pairs[:, 1]]
    )

    positive_threshold = np.quantile(differences, 0.25)
    negative_threshold = np.quantile(differences, 0.75)

    return positive_threshold, negative_threshold



def generate_balanced_pairs(
    future_returns,
    positive_threshold,
    negative_threshold,
    rng,
    split_name
):
    """Generate balanced positive and negative pairs."""

    size = len(future_returns)

    candidate_count = (
        PAIRS_PER_CLASS * CANDIDATE_MULTIPLIER * 2
    )

    candidates = sample_candidate_pairs(
        size,
        candidate_count,
        rng
    )

    # Require at least 72 candles between both samples.
    separated = (
        np.abs(candidates[:, 0] - candidates[:, 1]) >= 72
    )

    candidates = candidates[separated]

    differences = np.abs(
        future_returns[candidates[:, 0]]
        - future_returns[candidates[:, 1]]
    )

    positive_candidates = candidates[
        differences <= positive_threshold
    ]

    negative_candidates = candidates[
        differences >= negative_threshold
    ]

    if (
        len(positive_candidates) < PAIRS_PER_CLASS
        or len(negative_candidates) < PAIRS_PER_CLASS
    ):
        raise ValueError(
            f"Not enough candidate pairs for {split_name}. "
            f"Positive: {len(positive_candidates)}, "
            f"Negative: {len(negative_candidates)}"
        )

    # Select balanced pairs.
    positive_pairs = positive_candidates[
        rng.choice(
            len(positive_candidates),
            PAIRS_PER_CLASS,
            replace=False
        )
    ]

    negative_pairs = negative_candidates[
        rng.choice(
            len(negative_candidates),
            PAIRS_PER_CLASS,
            replace=False
        )
    ]

    # Verify temporal separation.
    assert np.all(
        np.abs(positive_pairs[:, 0] - positive_pairs[:, 1]) >= 72
    )

    assert np.all(
        np.abs(negative_pairs[:, 0] - negative_pairs[:, 1]) >= 72
    )

    pairs = np.concatenate(
        [positive_pairs, negative_pairs],
        axis=0
    )

    labels = np.concatenate([
        np.ones(PAIRS_PER_CLASS, dtype=np.int64),
        np.zeros(PAIRS_PER_CLASS, dtype=np.int64),
    ])

    # Shuffle pairs and labels together.
    order = rng.permutation(len(labels))

    pairs = pairs[order]
    labels = labels[order]

    print(f"\n{split_name} pairs")
    print("-" * 50)
    print("Total pairs:", len(pairs))
    print("Positive pairs:", np.sum(labels == 1))
    print("Negative pairs:", np.sum(labels == 0))

    return pairs, labels



def main():
    rng = np.random.default_rng(RANDOM_SEED)

    data = np.load(DATA_PATH, allow_pickle=False)
    splits = np.load(SPLITS_PATH, allow_pickle=False)

    y = data["y"]

    train_indices = splits["train_indices"]
    validation_indices = splits["validation_indices"]
    test_indices = splits["test_indices"]

    train_returns = y[
        train_indices,
        TARGET_HORIZON_INDEX
    ]

    validation_returns = y[
        validation_indices,
        TARGET_HORIZON_INDEX
    ]

    test_returns = y[
        test_indices,
        TARGET_HORIZON_INDEX
    ]

    print("Estimating thresholds from training data only")
    print("=" * 50)

    positive_threshold, negative_threshold = (
        estimate_thresholds(train_returns, rng)
    )

    print("Positive threshold:", positive_threshold)
    print("Negative threshold:", negative_threshold)

    train_pairs, train_labels = generate_balanced_pairs(
        train_returns,
        positive_threshold,
        negative_threshold,
        rng,
        "Training"
    )

    validation_pairs, validation_labels = (
        generate_balanced_pairs(
            validation_returns,
            positive_threshold,
            negative_threshold,
            rng,
            "Validation"
        )
    )

    test_pairs, test_labels = generate_balanced_pairs(
        test_returns,
        positive_threshold,
        negative_threshold,
        rng,
        "Testing"
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        OUTPUT_PATH,
        train_pairs=train_pairs,
        train_labels=train_labels,
        validation_pairs=validation_pairs,
        validation_labels=validation_labels,
        test_pairs=test_pairs,
        test_labels=test_labels,
        positive_threshold=positive_threshold,
        negative_threshold=negative_threshold,
    )

    print("\nSaved:", OUTPUT_PATH)
    print("Pair generation complete.")


if __name__ == "__main__":
    main()
