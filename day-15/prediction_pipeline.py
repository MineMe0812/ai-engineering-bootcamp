import pandas as pd
import joblib
import torch
from model import (
    build_model_a
)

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
    scaler = joblib.load("scaler.pkl")
    scaled_data = scaler.transform(df)
    tensor = torch.tensor(
        scaled_data, dtype=torch.float32
    )
    model = build_model_a()

    model.load_state_dict(
        torch.load(
            "best_model.pth",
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
        
    return class_names[predictions.item()]


market_data = {
    "price_change": -1.4162283661477026,
    "volume_change": -0.005242192613697183,
    "volatility": -2.3515155841944706,
    "price_volume_interaction": 1.0062577730028914,
    "absolute_price_change": -2.4607527856297384
}

prediction = predict_crypto_trend(market_data)
print("Predicted trend:", prediction)