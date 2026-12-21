import os
from dotenv import load_dotenv

load_dotenv()

APP_ENV = os.getenv("APP_ENV", "development")
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

MODEL_PATH = os.getenv("MODEL_PATH", "best_model.pth")
SCALER_PATH = os.getenv("SCALER_PATH", "scaler.pkl")

if __name__ == "__main__":
    print(f"Environment: {APP_ENV}")
    print(f"Debug mode: {DEBUG}")
    print(f"Model path: {MODEL_PATH}")
    print(f"Scaler path: {SCALER_PATH}")