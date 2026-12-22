
import pandas as pd
import numpy as np
import torch
import joblib

from sklearn.preprocessing import StandardScaler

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

# Load chronological splits
train_df = pd.read_csv("data/btc_5m_train_v3.csv")
val_df = pd.read_csv("data/btc_5m_val_v3.csv")
test_df = pd.read_csv("data/btc_5m_test_v3.csv")

X_train = train_df[FEATURE_COLUMNS].values
X_val = val_df[FEATURE_COLUMNS].values
X_test = test_df[FEATURE_COLUMNS].values

y_train = train_df["target"].values
y_val = val_df["target"].values
y_test = test_df["target"].values

# Fit scaler on training data only
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Convert to PyTorch tensors
tensors = {
    "X_train": torch.tensor(
        X_train_scaled, dtype=torch.float32
    ),
    "y_train": torch.tensor(
        y_train, dtype=torch.long
    ),
    "X_val": torch.tensor(
        X_val_scaled, dtype=torch.float32
    ),
    "y_val": torch.tensor(
        y_val, dtype=torch.long
    ),
    "X_test": torch.tensor(
        X_test_scaled, dtype=torch.float32
    ),
    "y_test": torch.tensor(
        y_test, dtype=torch.long
    ),
}

# Save artifacts
torch.save(tensors, "data/btc_5m_tensors_v3.pt")

joblib.dump(
    scaler,
    "data/btc_5m_scaler_v3.pkl"
)

print("V3 scaling complete")

print("\nTensor shapes:")

for name, tensor in tensors.items():
    print(name, tensor.shape)

print("\nTraining feature means:")
print(np.round(X_train_scaled.mean(axis=0), 4))

print("\nTraining feature standard deviations:")
print(np.round(X_train_scaled.std(axis=0), 4))

print("\nScaler saved: data/btc_5m_scaler_v3.pkl")
print("Tensors saved: data/btc_5m_tensors_v3.pt")
