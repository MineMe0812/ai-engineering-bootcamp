
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
)

from train_siamese import SiameseNetwork


DATA_PATH = Path("data/btc_pattern_dataset.npz")
SPLITS_PATH = Path("data/btc_siamese_splits.npz")
PAIRS_PATH = Path("data/btc_siamese_pairs.npz")
MODEL_PATH = Path("models/btc_siamese_best.pth")


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    data = np.load(DATA_PATH, allow_pickle=False)
    splits = np.load(SPLITS_PATH, allow_pickle=False)
    pairs_data = np.load(PAIRS_PATH, allow_pickle=False)

    X = data["X"].astype(np.float32)

    validation_indices = splits["validation_indices"]

    validation_patterns = torch.tensor(
        X[validation_indices],
        dtype=torch.float32,
        device=device
    )

    pairs = pairs_data["validation_pairs"]
    labels = pairs_data["validation_labels"]

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model = SiameseNetwork().to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    distances = []

    with torch.no_grad():
        for start in range(0, len(pairs), 512):
            batch_pairs = pairs[start:start + 512]

            left_indices = torch.tensor(
                batch_pairs[:, 0],
                dtype=torch.long,
                device=device
            )

            right_indices = torch.tensor(
                batch_pairs[:, 1],
                dtype=torch.long,
                device=device
            )

            left = validation_patterns[left_indices]
            right = validation_patterns[right_indices]

            left_embedding, right_embedding = model(
                left,
                right
            )

            batch_distances = F.pairwise_distance(
                left_embedding,
                right_embedding
            )

            distances.extend(
                batch_distances.cpu().numpy()
            )

    distances = np.asarray(distances)

    # Positive pairs should have smaller distances.
    similarity_scores = -distances

    auc = roc_auc_score(labels, similarity_scores)

    # Select a threshold using validation data only.
    distance_threshold = np.median(distances)

    predictions = (
        distances < distance_threshold
    ).astype(int)

    accuracy = accuracy_score(labels, predictions)

    positive_distances = distances[labels == 1]
    negative_distances = distances[labels == 0]

    print("Siamese Embedding Evaluation")
    print("=" * 55)

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Validation pairs:", len(labels))

    print("\nEmbedding distances")
    print("-" * 55)

    print(
        "Positive mean distance:",
        round(float(positive_distances.mean()), 5)
    )

    print(
        "Negative mean distance:",
        round(float(negative_distances.mean()), 5)
    )

    print(
        "Positive median distance:",
        round(float(np.median(positive_distances)), 5)
    )

    print(
        "Negative median distance:",
        round(float(np.median(negative_distances)), 5)
    )

    print("\nPair classification")
    print("-" * 55)

    print("ROC AUC:", round(float(auc), 4))
    print("Accuracy:", round(float(accuracy), 4))
    print("Distance threshold:", round(float(distance_threshold), 5))


if __name__ == "__main__":
    main()
