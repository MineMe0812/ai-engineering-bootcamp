
import copy
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

from train_btc_model_v2 import BTCClassifier


# ==========================================
# CONFIGURATION
# ==========================================

EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.001
PATIENCE = 5

N_SPLITS = 5
VALIDATION_SIZE = 3000
GAP = 1

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# REPRODUCIBILITY
# ==========================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==========================================
# LOAD DATA
# ==========================================

print("Loading one-year BTC dataset")
print("=" * 55)

data = torch.load(
    "btc_5m_tensors_v2.pt",
    weights_only=False
)

X = data["X_train"].numpy()
y = data["y_train"].numpy()

print("Training data:", X.shape)
print("Training labels:", y.shape)
print("Device:", DEVICE)


# ==========================================
# WALK-FORWARD SPLIT
# ==========================================

tscv = TimeSeriesSplit(
    n_splits=N_SPLITS,
    test_size=VALIDATION_SIZE,
    gap=GAP
)


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_fold(
    model,
    train_loader,
    X_val_tensor,
    y_val_tensor
):
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):

        # Training
        model.train()

        total_train_loss = 0.0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            loss.backward()

            optimizer.step()

            total_train_loss += (
                loss.item() * len(X_batch)
            )

        train_loss = (
            total_train_loss / len(train_loader.dataset)
        )

        # Validation
        model.eval()

        with torch.no_grad():

            val_outputs = model(X_val_tensor)

            val_loss = criterion(
                val_outputs,
                y_val_tensor
            ).item()

        # Early stopping
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    # Restore best model
    model.load_state_dict(best_state)

    return model, best_epoch, best_val_loss


# ==========================================
# WALK-FORWARD EXPERIMENT
# ==========================================

results = []

print("\nStarting Neural Network Walk-Forward Validation")
print("=" * 55)

for fold, (train_idx, val_idx) in enumerate(
    tscv.split(X),
    start=1
):

    print(f"\nFOLD {fold}")
    print("-" * 40)

    set_seed(SEED + fold)

    # Split fold data
    X_fold_train = X[train_idx]
    y_fold_train = y[train_idx]

    X_fold_val = X[val_idx]
    y_fold_val = y[val_idx]

    print("Training samples:", len(X_fold_train))
    print("Validation samples:", len(X_fold_val))

    # Fit scaler ONLY on fold training data
    scaler = StandardScaler()

    X_fold_train_scaled = scaler.fit_transform(
        X_fold_train
    )

    X_fold_val_scaled = scaler.transform(
        X_fold_val
    )

    # Convert to PyTorch tensors
    X_train_tensor = torch.tensor(
        X_fold_train_scaled,
        dtype=torch.float32
    )

    y_train_tensor = torch.tensor(
        y_fold_train,
        dtype=torch.long
    )

    X_val_tensor = torch.tensor(
        X_fold_val_scaled,
        dtype=torch.float32
    ).to(DEVICE)

    y_val_tensor = torch.tensor(
        y_fold_val,
        dtype=torch.long
    ).to(DEVICE)

    # DataLoader
    train_dataset = TensorDataset(
        X_train_tensor,
        y_train_tensor
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # Fresh model for each fold
    model = BTCClassifier().to(DEVICE)

    # Train
    model, best_epoch, best_val_loss = train_fold(
        model,
        train_loader,
        X_val_tensor,
        y_val_tensor
    )

    # Evaluate restored best model
    model.eval()

    with torch.no_grad():

        outputs = model(X_val_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[:, 1].cpu().numpy()

        predictions = (
            outputs.argmax(dim=1).cpu().numpy()
        )

    # Metrics
    accuracy = accuracy_score(
        y_fold_val,
        predictions
    )

    auc = roc_auc_score(
        y_fold_val,
        probabilities
    )

    brier = brier_score_loss(
        y_fold_val,
        probabilities
    )

    loss = log_loss(
        y_fold_val,
        probabilities,
        labels=[0, 1]
    )

    results.append({
        "accuracy": accuracy,
        "auc": auc,
        "brier": brier,
        "log_loss": loss,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss
    })

    print("Best epoch:", best_epoch)
    print("Best validation loss:", round(best_val_loss, 4))
    print("Accuracy:", round(accuracy, 4))
    print("ROC AUC:", round(auc, 4))
    print("Brier:", round(brier, 4))
    print("Log Loss:", round(loss, 4))


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\nNEURAL NETWORK WALK-FORWARD SUMMARY")
print("=" * 55)

for fold, result in enumerate(results, start=1):

    print(
        f"Fold {fold} | "
        f"Accuracy: {result['accuracy']:.4f} | "
        f"AUC: {result['auc']:.4f} | "
        f"Brier: {result['brier']:.4f} | "
        f"Log Loss: {result['log_loss']:.4f}"
    )

print("\nAVERAGE RESULTS")
print("=" * 40)

for metric in ["accuracy", "auc", "brier", "log_loss"]:

    average = np.mean([
        result[metric] for result in results
    ])

    std = np.std([
        result[metric] for result in results
    ])

    print(
        f"{metric}: {average:.4f} "
        f"(std: {std:.4f})"
    )

print("\nWalk-forward validation completed.")
