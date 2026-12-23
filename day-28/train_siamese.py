
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader


DATA_PATH = Path("data/btc_pattern_dataset.npz")
SPLITS_PATH = Path("data/btc_siamese_splits.npz")
PAIRS_PATH = Path("data/btc_siamese_pairs.npz")

MODEL_PATH = Path("models/btc_siamese_best.pth")

BATCH_SIZE = 256
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 5
MARGIN = 1.0

SEED = 42


class SiameseDataset(Dataset):
    def __init__(self, patterns, pairs, labels):
        self.patterns = torch.tensor(
            patterns,
            dtype=torch.float32
        )

        self.pairs = torch.tensor(
            pairs,
            dtype=torch.long
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        left_index, right_index = self.pairs[index]

        left = self.patterns[left_index]
        right = self.patterns[right_index]

        return left, right, self.labels[index]


class CNNEncoder(nn.Module):
    def __init__(self, embedding_size=64):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),

            nn.Linear(128, embedding_size)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        embedding = self.network(x)

        return F.normalize(embedding, p=2, dim=1)


class SiameseNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = CNNEncoder(embedding_size=64)

    def forward(self, left, right):
        left_embedding = self.encoder(left)
        right_embedding = self.encoder(right)

        return left_embedding, right_embedding


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, left, right, labels):
        distances = F.pairwise_distance(left, right)

        similar_loss = labels * distances.pow(2)

        dissimilar_loss = (
            (1 - labels)
            * F.relu(self.margin - distances).pow(2)
        )

        return (similar_loss + dissimilar_loss).mean()


def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_samples = 0

    for left, right, labels in loader:
        left = left.to(device)
        right = right.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            left_embedding, right_embedding = model(
                left,
                right
            )

            loss = criterion(
                left_embedding,
                right_embedding,
                labels
            )

            if training:
                loss.backward()
                optimizer.step()

        batch_size = len(labels)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    data = np.load(DATA_PATH, allow_pickle=False)
    splits = np.load(SPLITS_PATH, allow_pickle=False)
    pairs = np.load(PAIRS_PATH, allow_pickle=False)

    X = data["X"].astype(np.float32)

    train_indices = splits["train_indices"]
    validation_indices = splits["validation_indices"]

    train_patterns = X[train_indices]
    validation_patterns = X[validation_indices]

    train_dataset = SiameseDataset(
        train_patterns,
        pairs["train_pairs"],
        pairs["train_labels"]
    )

    validation_dataset = SiameseDataset(
        validation_patterns,
        pairs["validation_pairs"],
        pairs["validation_labels"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = SiameseNetwork().to(device)

    criterion = ContrastiveLoss(margin=MARGIN)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    best_validation_loss = float("inf")
    patience_counter = 0

    print("\nTraining Siamese CNN")
    print("=" * 60)

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        validation_loss = run_epoch(
            model,
            validation_loader,
            criterion,
            None,
            device
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {validation_loss:.6f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "margin": MARGIN,
                },
                MODEL_PATH
            )

            print("  Best model saved.")

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    print("\nTraining complete.")
    print("Best validation loss:", best_validation_loss)
    print("Model saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
