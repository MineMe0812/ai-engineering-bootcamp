import torch

from model import (
    build_model_b,
)

from preprocessing import (
    X_val_tensor,
)

model = build_model_b()

model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

with torch.no_grad():
    val_outputs = model(X_val_tensor)
    val_predictions = torch.argmax(
        val_outputs,
        dim=1
    )

print("Predictions:", val_predictions)
print("Prediction shape:", val_predictions.shape)

