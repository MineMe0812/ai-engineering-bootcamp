
import pandas as pd
import joblib
import torch

from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv(
    "data/btc_5m_features.csv",
    parse_dates=["timestamp"],
)

df = df.sort_values("timestamp").reset_index(drop=True)

# Features
feature_columns = [
    "volume",
    "price_return",
    "volatility_3h",
    "sma_12",
    "sma_36",
]

# Chronological split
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

# Scale features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, "btc_5m_scaler.pkl")

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(
    X_train_scaled, dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val_scaled, dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test_scaled, dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train.to_numpy(), dtype=torch.long
)

y_val_tensor = torch.tensor(
    y_val.to_numpy(), dtype=torch.long
)

y_test_tensor = torch.tensor(
    y_test.to_numpy(), dtype=torch.long
)

torch.save(
    {
        "X_train": X_train_tensor,
        "y_train": y_train_tensor,
        "X_val": X_val_tensor,
        "y_val": y_val_tensor,
        "X_test": X_test_tensor,
        "y_test": y_test_tensor,
    },
    "btc_5m_tensors.pt"
)
