import pandas as pd
import numpy as np

df = pd.read_csv("data/btc_1m_historical.csv")

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

print("Latest raw candles:")
print(df[["timestamp", "close"]].tail(5))

data = np.load("data/btc_1m_pattern_dataset.npz")

print("\nLatest labeled pattern:")
print(data["timestamps"][-1])