import torch
import torch.nn as nn
import torch.optim as optim
import copy

from torch.utils.data import TensorDataset, DataLoader

from preprocessing import (
    X_train_tensor,
    y_train_tensor,
    X_val_tensor,
    y_val_tensor
)

from model import (
    build_model_a,
    build_model_b,
    build_model_c
)

from save_results import save_experiment_results

dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

criterion = nn.CrossEntropyLoss()

epochs = 200
patience = 15

model_builders = {
    "Model A": build_model_a,
    "Model B": build_model_b,
    "Model C": build_model_c
}

learning_rates = [0.01, 0.05]
batch_sizes = [32, 840]

experiments = []
total_experiments = 0

for model_name, model in model_builders.items():
    for learning_rate in learning_rates:
        for batch_size in batch_sizes:
            total_experiments += 1
            experiments.append({
                "model": model_name,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "best_epoch": None,
                "training_loss": None,
                "validation_loss": None,
                "validation_accuracy": None
            })

results = []

for experiment in experiments:
    model_name = experiment["model"]
    learning_rate = experiment["learning_rate"]
    batch_size = experiment["batch_size"]

    model_builder = model_builders[model_name]
    
    torch.manual_seed(42)
    generator = torch.Generator()
    generator.manual_seed(42)

    model = model_builder()

    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_loss = float("inf")
    best_weights = None
    epochs_without_improvement = 0
    best_epoch = 0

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
            val_predictions = torch.argmax(
                val_outputs,
                dim=1
            )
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
        train_outputs = model(X_train_tensor)
        train_loss = criterion(
            train_outputs,
            y_train_tensor
        ).item()

        val_outputs = model(X_val_tensor)
        val_predictions = torch.argmax(
            val_outputs,
            dim=1
        )
        val_loss = criterion(
            val_outputs,
            y_val_tensor
        ).item()

        correct = (val_predictions == y_val_tensor).sum().item()
        accuracy = correct / len(y_val_tensor)

    experiment["best_epoch"] = best_epoch
    experiment["training_loss"] = train_loss
    experiment["validation_loss"] = val_loss
    experiment["validation_accuracy"] = accuracy
    experiment["best_weights"] = copy.deepcopy(model.state_dict())

    results.append(experiment)

save_experiment_results(results)
print("Experiment results saved successfully!")

best_experiment = None
best_accuracy = 0

for result in results:
    if (
        best_experiment is None
        or result['validation_accuracy'] > best_accuracy
        or (
            result['validation_accuracy'] == best_accuracy
            and result['validation_loss'] < best_experiment['validation_loss']
        )
    ):
        best_accuracy = result['validation_accuracy']
        best_experiment = result

    # print(
    #     f"Model: {result['model']} | "
    #     f"LR: {result['learning_rate']} | "
    #     f"Batch: {result['batch_size']} | "
    #     f"Best Epoch: {result['best_epoch']} | "
    #     f"Train Loss: {result['training_loss']:.4f} | "
    #     f"Val Loss: {result['validation_loss']:.4f} | "
    #     f"Val Accuracy: {result['validation_accuracy']:.4f}"
    # )


print("\nBEST EXPERIMENT")
print(f"Model: {best_experiment['model']}")
print(f"Learning Rate: {best_experiment['learning_rate']}")
print(f"Batch Size: {best_experiment['batch_size']}")
print(f"Best Epoch: {best_experiment['best_epoch']}")
print(f"Validation Loss: {best_experiment['validation_loss']:.4f}")
print(f"Validation Accuracy: {best_experiment['validation_accuracy']:.4f}")

best_model_builder = model_builders[best_experiment["model"]]
best_model = best_model_builder()
best_model.load_state_dict(
    best_experiment["best_weights"]
)
torch.save(
    best_model.state_dict(),
    "best_model.pth"
)
print("Best model checkpoint saved!")


