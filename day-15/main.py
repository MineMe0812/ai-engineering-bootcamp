from fastapi import FastAPI
from pydantic import BaseModel
import json

from prediction_pipeline import predict_crypto_trend

class MarketData(BaseModel):
    price_change: float
    volume_change: float
    volatility: float
    price_volume_interaction: float
    absolute_price_change: float

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Crypto Trend Prediction API"}

@app.post("/predict")
def predict(data: MarketData):
    market_data = data.model_dump()
    result = predict_crypto_trend(market_data)
    return {"prediction": result}