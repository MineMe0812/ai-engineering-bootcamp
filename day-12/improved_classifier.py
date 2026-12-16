
import torch
import torch.nn as nn
import torch.optim as optim
import copy
from torch.utils.data import TensorDataset, DataLoader
from model import (
    build_model_a,
    build_model_b,
    build_model_c,
)
from preprocessing import (
    X_train_tensor,
    y_train_tensor,
    X_val_tensor,
    y_val_tensor
)

learning_rate = 0.05
epochs = 200
patience = 15


dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

criterion = nn.CrossEntropyLoss()

results = {
    "Model A": {},
    "Model B": {},
    "Model C": {}
}

for model_method in results:
    batch_size = 840
    best_val_loss = float("inf")
    best_weights = None
    epochs_without_improvement = 0
    best_epoch = 0
    torch.manual_seed(42)
    if model_method == "Model A":
        model = build_model_a()
    elif model_method == "Model B":
        model = build_model_b()
    elif model_method == "Model C":
        model = build_model_c()

    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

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
            val_outputs = model(X_val_tensor)
            val_loss = criterion(
                val_outputs,
                y_val_tensor
            )
            current_val_loss = val_loss.item()

        if current_val_loss < best_val_loss:
            best_val_loss = current_val_loss
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

        
    model.load_state_dict(best_weights)

    model.eval()

    with torch.no_grad():
        final_outputs = model(X_train_tensor)
        final_loss = criterion(final_outputs, y_train_tensor).item()
        val_outputs = model(X_val_tensor)
        val_predictions = torch.argmax(
            val_outputs,
            dim=1
        )
        val_loss = criterion(
            val_outputs,
            y_val_tensor
        )
        final_val_loss = val_loss.item()
        correct = (val_predictions == y_val_tensor).sum().item()
        accuracy = correct / len(y_val_tensor)

    results[model_method] = {
        "best_epoch": best_epoch,
        "training_loss": final_loss,
        "validation_loss": final_val_loss,
        "validation_accuracy": accuracy
    }

print("\nModel Method COMPARISON")

for model_method, values in results.items():
    print(
        f"Model Method: {model_method} | "
        f"Best Epoch: {values['best_epoch']} | "
        f"Training Loss: {values['training_loss']:.4f} | "
        f"Validation Loss: {values['validation_loss']:.4f} | "
        f"Validation Accuracy: {values['validation_accuracy']:.4f}"
    )