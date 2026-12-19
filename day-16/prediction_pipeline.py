import pandas as pd
import joblib
import torch
from model import (
    build_model_a
)
from config import MODEL_PATH, SCALER_PATH

def predict_crypto_trend(market_data):
    class_names = {
        0: "UP",
        1: "DOWN",
        2: "SIDEWAYS"
    }
    feature_names = [
        "price_change",
        "volume_change",
        "volatility",
        "price_volume_interaction",
        "absolute_price_change"
    ]

    df = pd.DataFrame([market_data], columns=feature_names)
    scaler = joblib.load(SCALER_PATH)
    scaled_data = scaler.transform(df)
    tensor = torch.tensor(
        scaled_data, dtype=torch.float32
    )
    model = build_model_a()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )
    model.eval()
    with torch.no_grad():
        outputs = model(tensor)
        predictions = torch.argmax(
            outputs,
            dim=1
        )
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = predictions.item()
        confidence = probabilities[0, predicted_class].item()

        return {
            "prediction": class_names[predicted_class],
            "confidence": round(confidence, 4)
        }

