import logging
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import json
from pathlib import Path
from fastapi import BackgroundTasks

from prediction_pipeline import (
    predict_crypto_trend, load_prediction_assets
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)

def save_prediction_report(result):
    report_path = Path("reports/predictions.jsonl")

    try:
        report_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with report_path.open("a") as file:
            file.write(json.dumps(result) + "\n")

        logger.info("Prediction report saved successfully")

    except Exception:
        logger.exception("Failed to save prediction report")

class MarketData(BaseModel):
    price_change: float = Field(...)
    volume_change: float = Field(...)
    volatility: float = Field(ge=0)
    price_volume_interaction: float = Field(...)
    absolute_price_change: float = Field(ge=0)

app = FastAPI()
model = None
scaler = None
total_requests = 0
successful_requests = 0
failed_requests = 0
total_latency_ms = 0.0

@app.on_event("startup")
def startup_event():
    global model, scaler

    try:
        model, scaler = load_prediction_assets()
        logger.info("Model and scaler loaded successfully")

    except Exception:
        logger.exception("Failed to load model or scaler")
        raise

@app.get("/")
def home():
    logger.info("Home endpoint accessed")
    return {"message": "Crypto Trend Prediction API"}

@app.post("/predict")
def predict(data: MarketData, background_tasks: BackgroundTasks):
    start_time = time.perf_counter()
    market_data = data.model_dump()
    try:
        result = predict_crypto_trend(market_data, model, scaler)

        background_tasks.add_task(
            save_prediction_report,
            result
        )
        
        duration_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            "Prediction completed | prediction=%s | confidence=%s | duration_ms=%.2f",
            result["prediction"],
            result["confidence"],
            duration_ms
        )
        return result

    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again later."
        )

@app.get("/health/ready")
def readiness_check():
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready"
        )

    return {
        "status": "ready",
        "model": "loaded"
    }

@app.middleware("http")
async def monitor_requests(request, call_next):
    global total_requests
    global successful_requests
    global failed_requests
    global total_latency_ms

    start_time = time.perf_counter()

    response = await call_next(request)

    duration_ms = (time.perf_counter() - start_time) * 1000

    total_requests += 1
    total_latency_ms += duration_ms

    if response.status_code < 400:
        successful_requests += 1
    else:
        failed_requests += 1

    logger.info(
        "Request completed | method=%s | path=%s | status_code=%s | duration_ms=%.2f",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms
    )

    return response

@app.get("/metrics")
def get_metrics():
    average_latency_ms = (
        total_latency_ms / total_requests
        if total_requests > 0
        else 0
    )

    return {
        "total_requests": total_requests,
        "successful_requests": successful_requests,
        "failed_requests": failed_requests,
        "average_latency_ms": round(average_latency_ms, 2)
    }