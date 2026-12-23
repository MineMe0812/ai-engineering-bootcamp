
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader, TensorDataset

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

from train_siamese import SiameseNetwork


DATA_PATH = Path("data/btc_pattern_dataset.npz")
SPLITS_PATH = Path("data/btc_siamese_splits.npz")
MODEL_PATH = Path("models/btc_siamese_best.pth")

BATCH_SIZE = 512

HORIZONS = {
    "15 minutes": 0,
    "30 minutes": 1,
    "60 minutes": 2,
}


def extract_embeddings(model, patterns, device):
    """Extract embeddings using a frozen Siamese encoder."""

    dataset = TensorDataset(
        torch.tensor(patterns, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    embeddings = []

    model.eval()

    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)

            batch_embeddings = model.encoder(batch)

            embeddings.append(
                batch_embeddings.cpu().numpy()
            )

    return np.concatenate(embeddings, axis=0)


def evaluate_model(name, model, X_train, X_val, y_train, y_val):
    """Fit on training data and evaluate on validation data."""

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "name": name,
        "accuracy": accuracy_score(y_val, predictions),
        "auc": roc_auc_score(y_val, probabilities),
        "brier": brier_score_loss(y_val, probabilities),
        "log_loss": log_loss(y_val, probabilities),
        "avg_up_probability": probabilities.mean(),
    }


def print_result(result):
    print(f"\n{result['name']}")
    print("-" * 55)

    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"ROC AUC: {result['auc']:.4f}")
    print(f"Brier: {result['brier']:.4f}")
    print(f"Log Loss: {result['log_loss']:.4f}")
    print(
        f"Average UP probability: "
        f"{result['avg_up_probability']:.4f}"
    )


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    data = np.load(DATA_PATH, allow_pickle=False)
    splits = np.load(SPLITS_PATH, allow_pickle=False)

    X = data["X"].astype(np.float32)
    y = data["y"]

    train_indices = splits["train_indices"]
    validation_indices = splits["validation_indices"]

    X_train = X[train_indices]
    X_val = X[validation_indices]

    y_train_all = y[train_indices]
    y_val_all = y[validation_indices]

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    siamese = SiameseNetwork().to(device)

    siamese.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Freeze the encoder: no further training or fine-tuning.
    for parameter in siamese.parameters():
        parameter.requires_grad = False

    print("Extracting training embeddings...")

    train_embeddings = extract_embeddings(
        siamese,
        X_train,
        device
    )

    print("Extracting validation embeddings...")

    validation_embeddings = extract_embeddings(
        siamese,
        X_val,
        device
    )

    print("\nEmbedding shapes")
    print("=" * 55)
    print("Training:", train_embeddings.shape)
    print("Validation:", validation_embeddings.shape)

    for horizon_name, horizon_index in HORIZONS.items():
        y_train = (
            y_train_all[:, horizon_index] > 0
        ).astype(int)

        y_val = (
            y_val_all[:, horizon_index] > 0
        ).astype(int)

        print("\n" + "=" * 65)
        print(f"HORIZON: {horizon_name}")
        print("=" * 65)

        # Baseline: constant 50% probability.
        constant_probabilities = np.full(
            len(y_val),
            0.5
        )

        print("\nConstant 50% baseline")
        print("-" * 55)
        print(
            "Accuracy:",
            f"{accuracy_score(y_val, np.zeros(len(y_val), dtype=int)):.4f}"
        )
        print(
            "Brier:",
            f"{brier_score_loss(y_val, constant_probabilities):.4f}"
        )
        print(
            "Log Loss:",
            f"{log_loss(y_val, constant_probabilities):.4f}"
        )

        # Model 1: original 60-dimensional patterns.
        raw_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )

        raw_result = evaluate_model(
            "Raw pattern + Logistic Regression",
            raw_model,
            X_train,
            X_val,
            y_train,
            y_val
        )

        print_result(raw_result)

        # Model 2: learned 64-dimensional embeddings.
        embedding_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )

        embedding_result = evaluate_model(
            "Siamese embedding + Logistic Regression",
            embedding_model,
            train_embeddings,
            validation_embeddings,
            y_train,
            y_val
        )

        print_result(embedding_result)


if __name__ == "__main__":
    main()
