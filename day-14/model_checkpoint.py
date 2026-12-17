import torch
from model import build_model_b

model = build_model_b()

torch.save(
    model.state_dict(),
    "best_model.pth"
)

print("Model checkpoint saved successfully!")

model = build_model_b()

model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("Model checkpoint loaded successfully!")