
import random
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from btc_model import BTCClassifier


SEED = 42
BATCH_SIZE = 128
EPOCHS = 50
PATIENCE = 5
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

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

model = BTCClassifier()

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_loss = float("inf")
best_epoch = 0
patience_counter = 0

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

    average_train_loss = total_train_loss / len(train_dataset)

    model.eval()

    with torch.no_grad():

        val_outputs = model(X_val)

        val_loss = criterion(val_outputs, y_val)

        predictions = torch.argmax(val_outputs, dim=1)

        accuracy = (
            predictions == y_val
        ).float().mean().item()

    current_val_loss = val_loss.item()

    print(
        f"Epoch {epoch + 1:02d} | "
        f"Train Loss: {average_train_loss:.4f} | "
        f"Val Loss: {current_val_loss:.4f} | "
        f"Accuracy: {accuracy:.4f}"
    )

    if current_val_loss < best_val_loss:

        best_val_loss = current_val_loss
        best_epoch = epoch + 1
        patience_counter = 0

        torch.save(
            model.state_dict(),
            "early_stopping_btc_model.pth"
        )

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered!")
        break


print("\nTraining Summary")
print("Best epoch:", best_epoch)
print("Best validation loss:", round(best_val_loss, 4))
print("Model saved: early_stopping_btc_model.pth")
