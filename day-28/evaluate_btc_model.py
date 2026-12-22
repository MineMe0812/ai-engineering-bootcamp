import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
)

from btc_model import BTCClassifier

# Load data
data = torch.load("btc_5m_tensors.pt", weights_only=False)

X_test = data["X_test"]
y_test = data["y_test"]

# Load best model
model = BTCClassifier()
model.load_state_dict(
    torch.load("best_btc_model.pth", weights_only=True)
)

model.eval()

with torch.no_grad():
    outputs = model(X_test)
    predictions = torch.argmax(outputs, dim=1)

y_true = y_test.numpy()
y_pred = predictions.numpy()

print("Test Accuracy:", accuracy_score(y_true, y_pred))
print("Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=["DOWN", "UP"],
        zero_division=0,
    )
)

# Baselines
print("\nBaseline Results:")
print("Always DOWN:", accuracy_score(y_true, [0] * len(y_true)))
print("Always UP:", accuracy_score(y_true, [1] * len(y_true)))