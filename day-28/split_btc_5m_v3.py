
import pandas as pd

df = pd.read_csv(
    "data/btc_5m_features_v3.csv",
    parse_dates=["timestamp"]
)

# Chronological split
n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_df = df.iloc[:train_end].copy()
val_df = df.iloc[train_end:val_end].copy()
test_df = df.iloc[val_end:].copy()

# Save splits
train_df.to_csv(
    "data/btc_5m_train_v3.csv",
    index=False
)

val_df.to_csv(
    "data/btc_5m_val_v3.csv",
    index=False
)

test_df.to_csv(
    "data/btc_5m_test_v3.csv",
    index=False
)

print("V3 chronological split complete")

print("\nDataset sizes:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\nDate ranges:")

print(
    "Train:",
    train_df["timestamp"].min(),
    "->",
    train_df["timestamp"].max()
)

print(
    "Validation:",
    val_df["timestamp"].min(),
    "->",
    val_df["timestamp"].max()
)

print(
    "Test:",
    test_df["timestamp"].min(),
    "->",
    test_df["timestamp"].max()
)
