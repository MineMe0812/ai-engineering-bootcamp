import pandas as pd
import joblib
import torch

from sklearn.preprocessing import StandardScaler

df = pd.read_csv(
    "data/btc_5m_features_v2.csv",
    parse_dates=["timestamp"]
)

df = df.sort_values("timestamp").reset_index(drop=True)

feature_columns = [
    "volume_ratio",
    "price_return",
    "volatility_3h",
    "sma_12_distance",
    "sma_36_distance",
]

train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:val_end]
test_df = df.iloc[val_end:]

X_train = train_df[feature_columns]
y_train = train_df["target"]

X_val = val_df[feature_columns]
y_val = val_df["target"]

X_test = test_df[feature_columns]
y_test = test_df["target"]

# Fit only on training data
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, "btc_5m_scaler_v2.pkl")

# Convert to PyTorch tensors
tensors = {
    "X_train": torch.tensor(X_train_scaled, dtype=torch.float32),
    "y_train": torch.tensor(y_train.to_numpy(), dtype=torch.long),
    "X_val": torch.tensor(X_val_scaled, dtype=torch.float32),
    "y_val": torch.tensor(y_val.to_numpy(), dtype=torch.long),
    "X_test": torch.tensor(X_test_scaled, dtype=torch.float32),
    "y_test": torch.tensor(y_test.to_numpy(), dtype=torch.long),
}

torch.save(tensors, "btc_5m_tensors_v2.pt")

print("Tensor shapes:")

for name, tensor in tensors.items():
    print(name, tensor.shape)

print("\nTraining means:")
print(X_train_scaled.mean(axis=0).round(4))

print("\nTraining standard deviations:")
print(X_train_scaled.std(axis=0).round(4))

print("\nSaved:")
print("btc_5m_scaler_v2.pkl")
print("btc_5m_tensors_v2.pt")