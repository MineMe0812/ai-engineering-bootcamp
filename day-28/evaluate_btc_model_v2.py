import torch

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
)

from btc_model import BTCClassifier

data = torch.load(
    "btc_5m_tensors_v2.pt",
    weights_only=False
)

X_test = data["X_test"]
y_test = data["y_test"]

model = BTCClassifier()

model.load_state_dict(
    torch.load(
        "best_btc_model_v2.pth",
        weights_only=True
    )
)

model.eval()

with torch.no_grad():
    outputs = model(X_test)
    predictions = torch.argmax(outputs, dim=1)

y_true = y_test.numpy()
y_pred = predictions.numpy()

print("V2 Test Accuracy:", accuracy_score(y_true, y_pred))

print(
    "V2 Balanced Accuracy:",
    balanced_accuracy_score(y_true, y_pred)
)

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