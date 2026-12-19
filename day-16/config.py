import os
from dotenv import load_dotenv

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH")
SCALER_PATH = os.getenv("SCALER_PATH")

if __name__ == "__main__":
    print(f"Model path: {MODEL_PATH}")
    print(f"Scaler path: {SCALER_PATH}")