
import pandas as pd
import numpy as np

df = pd.read_csv(
    "data/btc_5m_features_v3.csv",
    parse_dates=["timestamp"]
)

FEATURE_COLUMNS = [
    "volume_ratio",
    "price_return",
    "volatility_3h",
    "sma_12_distance",
    "sma_36_distance",
    "rsi_14",
    "ema_12_distance",
    "ema_26_distance",
    "macd_normalized",
    "macd_signal_normalized",
    "macd_histogram_normalized",
    "atr_14_normalized",
]

print("Rows:", len(df))
print("Features:", len(FEATURE_COLUMNS))

print("\nMissing values:")
print(df.isnull().sum())

print("\nInfinite values:")
print(
    np.isinf(df[FEATURE_COLUMNS]).sum()
)

print("\nDuplicate timestamps:")
print(df["timestamp"].duplicated().sum())

print("\nChronological order:")
print(df["timestamp"].is_monotonic_increasing)

print("\nTarget distribution:")
print(df["target"].value_counts().sort_index())

print("\nFeature statistics:")
print(df[FEATURE_COLUMNS].describe().round(5))

print("\nValidation complete.")
