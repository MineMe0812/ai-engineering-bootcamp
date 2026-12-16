
import torch
import torch.nn as nn
import torch.optim as optim
import copy
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from model import build_model
from preprocessing import (
    X_train_tensor,
    y_train_tensor,
    X_val_tensor,
    y_val_tensor
)

learning_rate = 0.05

batch_size = 840

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

criterion = nn.CrossEntropyLoss()

results = {}


torch.manual_seed(42)
model = build_model()

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

optimizer = optim.Adam(
    model.parameters(),
    lr=learning_rate
)

train_losses = []
val_losses = []

epochs = 200
patience = 15

best_val_loss = float("inf")
best_weights = None
epochs_without_improvement = 0
best_epoch = 0

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(outputs, y_batch)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * len(X_batch)

    average_train_loss = total_loss / len(train_dataset)

    train_losses.append(average_train_loss)

    model.eval()

    with torch.no_grad():
        val_outputs = model(X_val_tensor)
        val_predictions = torch.argmax(
            val_outputs,
            dim=1
        )
        val_loss = criterion(
            val_outputs,
            y_val_tensor
        )

    current_val_loss = val_loss.item()
    val_losses.append(current_val_loss)

    if current_val_loss < best_val_loss:
        best_val_loss = current_val_loss
        best_weights = copy.deepcopy(model.state_dict())
        best_epoch = epoch + 1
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

with torch.no_grad():
    val_outputs = model(X_val_tensor)
    val_predictions = torch.argmax(
        val_outputs,
        dim=1
    )
    val_loss = criterion(
        val_outputs,
        y_val_tensor
    )

    correct = (val_predictions == y_val_tensor).sum().item()
    accuracy = correct / len(y_val_tensor)


plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")

plt.legend()
plt.grid(True)

plt.savefig("learning_curves.png", dpi=300, bbox_inches="tight")

print(f"Best epoch: {best_epoch}")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Validation Accuracy: {accuracy:.4f}")
print(f"Validation loss: {val_loss.item():.4f}")