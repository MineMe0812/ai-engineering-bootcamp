
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from btc_model import BTCClassifier

# Reproducibility
torch.manual_seed(42)

# Configuration
EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 0.001
PATIENCE = 5

MODEL_PATH = "btc_5m_model_1year.pth"

# Load data
data = torch.load(
    "btc_5m_tensors_v2.pt",
    weights_only=False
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
model = BTCClassifier()

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Early stopping
best_val_loss = float("inf")
best_epoch = 0
patience_counter = 0

print("Starting one-year BTC model training")
print("=" * 55)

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

    train_loss = total_train_loss / len(train_dataset)

    # Validation
    model.eval()

    with torch.no_grad():

        val_outputs = model(X_val)

        val_loss = criterion(val_outputs, y_val)

        predictions = torch.argmax(
            val_outputs,
            dim=1
        )

        val_accuracy = (
            predictions == y_val
        ).float().mean()

    current_val_loss = val_loss.item()

    # Checkpoint and early stopping
    if current_val_loss < best_val_loss:

        best_val_loss = current_val_loss
        best_epoch = epoch + 1
        patience_counter = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        status = "SAVED"

    else:

        patience_counter += 1
        status = f"Patience: {patience_counter}/{PATIENCE}"

    print(
        f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {current_val_loss:.4f} "
        f"Val Accuracy: {val_accuracy.item():.4f} "
        f"| {status}"
    )

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered!")
        break

print("\nTraining Summary")
print("=" * 55)
print("Best epoch:", best_epoch)
print("Best validation loss:", round(best_val_loss, 4))
print("Model saved:", MODEL_PATH)
