import torch

from model import build_model_a

model = build_model_a()

model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("Model checkpoint loaded successfully!")

