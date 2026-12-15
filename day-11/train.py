import random
import numpy as np
import torch

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

import torch.nn as nn
import torch.optim as optim

from model import model
from preprocessing import (
    X_train_tensor,
    y_train_tensor,
    X_val_tensor,
    y_val_tensor,
    X_test_tensor,
    y_test_tensor
)
from sklearn.metrics import confusion_matrix, classification_report



criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 100

for epoch in range(epochs):
    model.train()

    optimizer.zero_grad()

    outputs = model(X_train_tensor)

    loss = criterion(outputs, y_train_tensor)

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

model.eval()

with torch.no_grad():
    val_outputs = model(X_val_tensor)

    val_predictions = torch.argmax(
        val_outputs,
        dim=1
    )

    correct = (val_predictions == y_val_tensor).sum().item()

    accuracy = correct / len(y_val_tensor)

print(f"Validation Accuracy: {accuracy:.4f}")

with torch.no_grad():
    test_outputs = model(X_test_tensor)

    test_predictions = torch.argmax(
        test_outputs,
        dim=1
    )

    correct = (test_predictions == y_test_tensor).sum().item()

    test_accuracy = correct / len(y_test_tensor)

print(f"Test Accuracy: {test_accuracy:.4f}")

cm = confusion_matrix(
    y_test_tensor.numpy(),
    test_predictions.numpy()
)

print("Confusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test_tensor.numpy(),
    test_predictions.numpy(),
    target_names=["UP", "DOWN", "SIDEWAYS"],
    digits=4,
    labels=[0, 1, 2]
))