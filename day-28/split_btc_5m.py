
import pandas as pd

# Load features
df = pd.read_csv(
    "data/btc_5m_features.csv",
    parse_dates=["timestamp"],
)

# Ensure chronological order
df = df.sort_values("timestamp").reset_index(drop=True)

# Calculate split boundaries
train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

# Split chronologically (no shuffling)
train_df = df.iloc[:train_end].copy()
val_df = df.iloc[train_end:val_end].copy()
test_df = df.iloc[val_end:].copy()

# Feature columns
feature_columns = [
    "volume",
    "price_return",
    "volatility_3h",
    "sma_12",
    "sma_36",
]

# Separate features and targets
X_train = train_df[feature_columns]
y_train = train_df["target"]

X_val = val_df[feature_columns]
y_val = val_df["target"]

X_test = test_df[feature_columns]
y_test = test_df["target"]

# Display results
print("BTC 5-minute dataset split")

print("\nDataset sizes:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\nTimestamp ranges:")
print("Train:", train_df["timestamp"].min(), "->", train_df["timestamp"].max())
print("Validation:", val_df["timestamp"].min(), "->", val_df["timestamp"].max())
print("Test:", test_df["timestamp"].min(), "->", test_df["timestamp"].max())

print("\nTarget distribution:")
print("Train:\n", y_train.value_counts().sort_index())
print("Validation:\n", y_val.value_counts().sort_index())
print("Test:\n", y_test.value_counts().sort_index())

print("\nFeature shapes:")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)
