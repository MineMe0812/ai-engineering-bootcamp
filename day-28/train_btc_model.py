import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from btc_model import BTCClassifier

torch.manual_seed(42)

# Load tensors
data = torch.load("btc_5m_tensors.pt", weights_only=False)

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

# DataLoader
train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)

# Model
model = BTCClassifier()

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Training
epochs = 30
best_val_loss = float("inf")

for epoch in range(epochs):

    model.train()
    train_loss = 0.0

    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()

        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # Validation
    model.eval()

    with torch.no_grad():
        val_outputs = model(X_val)
        val_loss = criterion(val_outputs, y_val)

        predictions = torch.argmax(val_outputs, dim=1)
        val_accuracy = (predictions == y_val).float().mean()

    if val_loss.item() < best_val_loss:
        best_val_loss = val_loss.item()
        torch.save(model.state_dict(), "best_btc_model.pth")

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss.item():.4f} "
        f"Val Accuracy: {val_accuracy.item():.4f}"
    )

print("\nTraining complete.")
print("Best validation loss:", round(best_val_loss, 4))
print("Best model saved: best_btc_model.pth")