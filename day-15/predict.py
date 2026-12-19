import torch

from model import build_model_a

def predict_trend(model, new_data):
    model.eval()
    with torch.no_grad():
        outputs = model(new_data)
        predictions = torch.argmax(
            outputs,
            dim=1
        )

    return predictions