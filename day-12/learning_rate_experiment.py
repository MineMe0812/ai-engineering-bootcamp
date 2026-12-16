
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import TensorDataset, DataLoader
from model import build_model
from preprocessing import (
    X_train_tensor,
    y_train_tensor,
    X_val_tensor,
    y_val_tensor
)

learning_rate = 0.05

batch_sizes = [16, 32, 64, 128, 840]

dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

criterion = nn.CrossEntropyLoss()

results = {}

for batch_size in batch_sizes:
    torch.manual_seed(42)
    model = build_model()

    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    epochs = 100

    for epoch in range(epochs):
        model.train()

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            loss.backward()

            optimizer.step()

    model.eval()

    with torch.no_grad():
        final_outputs = model(X_train_tensor)
        final_loss = criterion(final_outputs, y_train_tensor).item()

        val_outputs = model(X_val_tensor)

        val_predictions = torch.argmax(
            val_outputs,
            dim=1
        )

        correct = (val_predictions == y_val_tensor).sum().item()

        accuracy = correct / len(y_val_tensor)

    results[batch_size] = {
        "training_loss": final_loss,
        "validation_accuracy": accuracy
    }

print("\nBatch Size COMPARISON")

for batch_size, metrics in results.items():
    print(
        f"Batch Szie: {batch_size} | "
        f"Loss: {metrics['training_loss']:.4f} | "
        f"Validation Accuracy: {metrics['validation_accuracy']:.4f}"
    )