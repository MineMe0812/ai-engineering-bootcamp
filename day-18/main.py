from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from prediction_pipeline import predict_crypto_trend

class MarketData(BaseModel):
    price_change: float = Field(...)
    volume_change: float = Field(...)
    volatility: float = Field(ge=0)
    price_volume_interaction: float = Field(...)
    absolute_price_change: float = Field(ge=0)

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Crypto Trend Prediction API"}

@app.post("/predict")
def predict(data: MarketData):
    market_data = data.model_dump()
    try:
        result = predict_crypto_trend(market_data)
        return result

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again later."
        )