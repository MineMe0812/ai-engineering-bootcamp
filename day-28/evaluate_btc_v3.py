
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

# Model architecture
class BTCClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(12, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        )

    def forward(self, x):
        return self.network(x)


# Load data
data = torch.load(
    "data/btc_5m_tensors_v3.pt",
    map_location="cpu",
    weights_only=True
)

X_val = data["X_val"]
y_val = data["y_val"].numpy()

# Load best model
model = BTCClassifier()

model.load_state_dict(
    torch.load(
        "btc_5m_model_v3.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Predictions
with torch.no_grad():
    logits = model(X_val)

    probabilities = torch.softmax(
        logits,
        dim=1
    )

    up_probabilities = probabilities[:, 1].numpy()

    predictions = probabilities.argmax(dim=1).numpy()

# Metrics
accuracy = accuracy_score(
    y_val,
    predictions
)

auc = roc_auc_score(
    y_val,
    up_probabilities
)

brier = brier_score_loss(
    y_val,
    up_probabilities
)

logloss = log_loss(
    y_val,
    probabilities.numpy()
)

print("\nV3 Validation Results")
print("=" * 40)

print(f"Accuracy: {accuracy:.4f}")
print(f"ROC AUC: {auc:.4f}")
print(f"Brier Score: {brier:.4f}")
print(f"Log Loss: {logloss:.4f}")

print(
    f"Average UP probability: "
    f"{up_probabilities.mean():.4f}"
)
