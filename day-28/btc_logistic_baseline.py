import torch

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
)

# Load tensors
data = torch.load("btc_5m_tensors.pt", weights_only=False)

X_train = data["X_train"].numpy()
y_train = data["y_train"].numpy()

X_val = data["X_val"].numpy()
y_val = data["y_val"].numpy()

# Train Logistic Regression
model = LogisticRegression(
    max_iter=1000,
    random_state=42,
)

model.fit(X_train, y_train)

# Validation predictions
predictions = model.predict(X_val)

print("Logistic Regression — Validation Results")

print(
    "Accuracy:",
    round(accuracy_score(y_val, predictions), 4)
)

print(
    "Balanced Accuracy:",
    round(balanced_accuracy_score(y_val, predictions), 4)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        predictions,
        target_names=["DOWN", "UP"],
        zero_division=0,
    )
)