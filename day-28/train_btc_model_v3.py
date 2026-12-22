
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Configuration
EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 0.001
PATIENCE = 5

torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# Load tensors
data = torch.load(
    "data/btc_5m_tensors_v3.pt",
    map_location="cpu",
    weights_only=True
)

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# Model
class BTCClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(12, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 2)
        )

    def forward(self, x):
        return self.network(x)


model = BTCClassifier().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_loss = float("inf")
best_epoch = 0
patience_counter = 0

# Training
for epoch in range(EPOCHS):

    model.train()
    total_train_loss = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(outputs, y_batch)

        loss.backward()
        optimizer.step()

        total_train_loss += (
            loss.item() * len(X_batch)
        )

    avg_train_loss = (
        total_train_loss / len(train_dataset)
    )

    # Validation
    model.eval()

    with torch.no_grad():
        val_outputs = model(X_val.to(device))

        val_loss = criterion(
            val_outputs,
            y_val.to(device)
        ).item()

        val_predictions = val_outputs.argmax(dim=1)

        val_accuracy = (
            val_predictions.cpu() == y_val
        ).float().mean().item()

    print(
        f"Epoch {epoch + 1:02d} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    # Early stopping
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch + 1
        patience_counter = 0

        torch.save(
            model.state_dict(),
            "btc_5m_model_v3.pth"
        )

    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("\nEarly stopping triggered.")
        break

print("\nTraining complete")
print("Best epoch:", best_epoch)
print("Best validation loss:", round(best_val_loss, 4))
print("Model saved: btc_5m_model_v3.pth")
