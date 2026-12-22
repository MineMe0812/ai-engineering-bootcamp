
import random
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from btc_model import BTCClassifier


SEED = 42
EPOCHS = 15
BATCH_SIZES = [32, 64, 128, 256]
LEARNING_RATE = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


data = torch.load("btc_5m_tensors_v2.pt", weights_only=False)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

train_dataset = TensorDataset(X_train, y_train)


criterion = nn.CrossEntropyLoss()


for batch_size in BATCH_SIZES:

    # Reset seed so experiments start from the same weights.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    model = BTCClassifier()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    print(f"\nBatch Size: {batch_size}")
    print("-" * 40)

    for epoch in range(EPOCHS):

        model.train()
        total_train_loss = 0.0

        for X_batch, y_batch in train_loader:

            optimizer.zero_grad()

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            loss.backward()

            optimizer.step()

            total_train_loss += loss.item() * len(X_batch)

        average_train_loss = (
            total_train_loss / len(train_dataset)
        )

        model.eval()

        with torch.no_grad():

            val_outputs = model(X_val)

            val_loss = criterion(val_outputs, y_val)

            predictions = torch.argmax(
                val_outputs,
                dim=1
            )

            accuracy = (
                predictions == y_val
            ).float().mean().item()

        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch + 1:02d} | "
                f"Train Loss: {average_train_loss:.4f} | "
                f"Val Loss: {val_loss.item():.4f} | "
                f"Val Accuracy: {accuracy:.4f}"
            )
