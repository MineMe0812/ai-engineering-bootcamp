import pandas as pd
import torch
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


df = pd.read_csv("crypto_trend_data.csv")

df["price_volume_interaction"] = (
    df["price_change"] * df["volume_change"]
)

df["absolute_price_change"] = df["price_change"].abs()

X = df[[
    "price_change",
    "volume_change",
    "volatility",
    "price_volume_interaction",
    "absolute_price_change"
]]

y = df["label"].map({
    "UP": 0,
    "DOWN": 1,
    "SIDEWAYS": 2
})

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, "scaler.pkl")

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
    y_train.values, dtype=torch.long
)

y_val_tensor = torch.tensor(
    y_val.values, dtype=torch.long
)

y_test_tensor = torch.tensor(
    y_test.values, dtype=torch.long
)