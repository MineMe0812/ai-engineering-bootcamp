import pandas as pd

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

print("Dataset sizes:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\nTimestamp ranges:")
print("Train:", train_df["timestamp"].min(), "->", train_df["timestamp"].max())
print("Validation:", val_df["timestamp"].min(), "->", val_df["timestamp"].max())
print("Test:", test_df["timestamp"].min(), "->", test_df["timestamp"].max())

print("\nFeature shapes:")
print("X_train:", train_df[feature_columns].shape)
print("X_val:", val_df[feature_columns].shape)
print("X_test:", test_df[feature_columns].shape)