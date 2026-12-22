
import torch

from btc_model import BTCClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

data = torch.load(
    "btc_5m_tensors_v2.pt",
    weights_only=False
)

X_val = data["X_val"]
y_val = data["y_val"].numpy()

model = BTCClassifier()

model.load_state_dict(
    torch.load(
        "btc_5m_model_1year.pth",
        weights_only=True
    )
)

model.eval()

with torch.no_grad():

    logits = model(X_val)

    probabilities = torch.softmax(
        logits,
        dim=1
    )

    up_probabilities = probabilities[:, 1].numpy()

    predictions = torch.argmax(
        logits,
        dim=1
    ).numpy()

print("One-Year BTC Model — Validation Results")
print("=" * 50)

print(
    "Accuracy:",
    round(accuracy_score(y_val, predictions), 4)
)

print(
    "ROC AUC:",
    round(roc_auc_score(y_val, up_probabilities), 4)
)

print(
    "Brier Score:",
    round(brier_score_loss(y_val, up_probabilities), 4)
)

print(
    "Log Loss:",
    round(log_loss(y_val, up_probabilities), 4)
)

print(
    "Average UP probability:",
    round(up_probabilities.mean(), 4)
)
