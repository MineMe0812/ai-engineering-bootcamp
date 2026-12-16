
import torch
import torch.nn as nn
import torch.optim as optim
import copy
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from model import (
    build_model_b
)
from preprocessing import (
    X_train_tensor,
    y_train_tensor,
    X_val_tensor,
    y_val_tensor,
    X_test_tensor,
    y_test_tensor
)

learning_rate = 0.05

batch_size = 840

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

criterion = nn.CrossEntropyLoss()

torch.manual_seed(42)
model = build_model_b()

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

    # if (epoch + 1) % 20 == 0:
    #     print(
    #         f"Epoch {epoch + 1}, "
    #         f"Train Loss: {average_train_loss:.4f}, "
    #         f"Validation Loss: {current_val_loss:.4f}"
    #     )

    # if epochs_without_improvement >= patience:
    #     print(f"Early stopping at epoch {epoch + 1}")
    #     break


model.load_state_dict(best_weights)

print(f"Best epoch: {best_epoch}")
print(f"Best validation loss: {best_val_loss:.4f}")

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

with torch.no_grad():
    test_outputs = model(X_test_tensor)
    test_predictions = torch.argmax(
        test_outputs,
        dim=1
    )
    test_loss = criterion(
        test_outputs,
        y_test_tensor
    )
    current_test_loss = test_loss.item()
    test_accuracy = accuracy_score(
        y_test_tensor.numpy(),
        test_predictions.numpy()
    )


test_precision = precision_score(y_test_tensor, test_predictions, average="weighted", zero_division=0)
test_recall = recall_score(y_test_tensor, test_predictions, average="weighted", zero_division=0)
test_f1 = f1_score(y_test_tensor, test_predictions, average="weighted", zero_division=0)

print(
    f"Test loss: {current_test_loss:.4f} | "
    f"Test accuracy: {test_accuracy:.4f} | "
    f"Test precision: {test_precision:.4f} | "
    f"Test recall: {test_recall:.4f} | "
    f"Test F1-score: {test_f1:.4f}"
)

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



    