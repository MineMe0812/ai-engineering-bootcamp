import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import copy

from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv("crypto_market_data.csv")

df["price_volume_interaction"] = (
    df["price_change"] * df["volume_change"]
)

df["absolute_price_change"] = df["price_change"].abs()

X = df[[
    "price_change",
    "volume_change",
    "volatility",
    "price_volume_interaction",
    "absolute_price_change"
]]

y = df["label"].map({"DOWN": 0, "UP": 1})

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

X_train_tensor = torch.tensor(
    X_train_scaled, dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val_scaled, dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test_scaled, dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train.values, dtype=torch.float32
).view(-1, 1)

y_val_tensor = torch.tensor(
    y_val.values, dtype=torch.float32
).view(-1, 1)

y_test_tensor = torch.tensor(
    y_test.values, dtype=torch.float32
).view(-1, 1)

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

model = nn.Sequential(
    nn.Linear(5, 64),
    nn.ReLU(),

    nn.Linear(64, 32),
    nn.ReLU(),

    nn.Linear(32, 1),
    nn.Sigmoid()
)

loss_function = nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.005
)

epochs = 200
patience = 20

best_val_loss = float("inf")
best_weights = None
epochs_without_improvement = 0

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for X_batch, y_batch in train_loader:
        predictions = model(X_batch)

        loss = loss_function(predictions, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(X_batch)

    average_train_loss = total_loss / len(train_dataset)

    model.eval()

    with torch.no_grad():
        val_predictions = model(X_val_tensor)
        val_loss = loss_function(
            val_predictions,
            y_val_tensor
        )

    current_val_loss = val_loss.item()

    if current_val_loss < best_val_loss:
        best_val_loss = current_val_loss
        best_weights = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if (epoch + 1) % 20 == 0:
        print(
            f"Epoch {epoch + 1}, "
            f"Train Loss: {average_train_loss:.4f}, "
            f"Validation Loss: {current_val_loss:.4f}"
        )

    if epochs_without_improvement >= patience:
        print(f"Early stopping at epoch {epoch + 1}")
        break

model.load_state_dict(best_weights)

model.eval()

with torch.no_grad():
    test_predictions = model(X_test_tensor)

predicted_labels = (
    test_predictions >= 0.5
).int().numpy().flatten()

actual_labels = y_test_tensor.numpy().flatten().astype(int)

accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

print("Test Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(actual_labels, predicted_labels))

print("\nClassification Report:")
print(classification_report(
    actual_labels,
    predicted_labels,
    target_names=["DOWN", "UP"],
    zero_division=0
))