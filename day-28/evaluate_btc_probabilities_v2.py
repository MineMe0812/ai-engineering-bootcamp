import torch

from btc_model import BTCClassifier

from sklearn.metrics import (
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
        "best_btc_model_v2.pth",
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

print("V2 Probability Evaluation — Validation Set")

print(
    "\nROC AUC:",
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
    "\nAverage predicted UP probability:",
    round(up_probabilities.mean(), 4)
)

print("\nExample predictions:")

for probability, actual in zip(
    up_probabilities[:10],
    y_val[:10]
):
    print(
        f"UP: {probability:.4f} | "
        f"DOWN: {1 - probability:.4f} | "
        f"Actual: {'UP' if actual == 1 else 'DOWN'}"
    )