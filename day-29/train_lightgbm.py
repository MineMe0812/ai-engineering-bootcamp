
import pandas as pd
import numpy as np


# ============================================================
# 1. Load dataset
# ============================================================

df = pd.read_csv("btc_lightgbm_dataset.csv")

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True,
)

feature_columns = [
    "return_1m",
    "return_5m",
    "return_15m",
    "return_60m",
    "volatility_15m",
    "volatility_60m",
    "volume_ratio",
    "high_low_range",
    "close_position",
]

targets = [
    "target_5m",
    "target_15m",
    "target_30m",
]


# ============================================================
# 2. Chronological split with purge gap
# ============================================================

n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

# Maximum prediction horizon: 30 minutes
PURGE_GAP = 30

train_df = df.iloc[
    :train_end - PURGE_GAP
].copy()

val_df = df.iloc[
    train_end:val_end - PURGE_GAP
].copy()

test_df = df.iloc[
    val_end:
].copy()

print("Purged chronological split")
print("=" * 50)

for name, part in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df),
]:
    print(f"\n{name}")
    print("Rows:", len(part))
    print("Start:", part["timestamp"].iloc[0])
    print("End:", part["timestamp"].iloc[-1])


# ============================================================
# 3. Verify boundaries
# ============================================================

assert (
    train_df["timestamp"].max()
    < val_df["timestamp"].min()
)

assert (
    val_df["timestamp"].max()
    < test_df["timestamp"].min()
)

print("\nChronological split with purge gaps verified!")

# ============================================================
# 4. Prepare X and y
# ============================================================

X_train = train_df[feature_columns]
X_val = val_df[feature_columns]
X_test = test_df[feature_columns]

print("\nFeature shapes")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# ============================================================
# 5. Display target distributions
# ============================================================

for target in targets:

    print(f"\n{target}")

    for name, part in [
        ("Train", train_df),
        ("Validation", val_df),
        ("Test", test_df),
    ]:

        up_rate = part[target].mean()

        print(
            f"{name}: "
            f"UP={up_rate:.4f}, "
            f"DOWN={1 - up_rate:.4f}"
        )


# ============================================================
# 6. Save split datasets
# ============================================================

train_df.to_csv(
    "btc_train.csv",
    index=False,
)

val_df.to_csv(
    "btc_validation.csv",
    index=False,
)

test_df.to_csv(
    "btc_test.csv",
    index=False,
)

print("\nSaved:")
print("btc_train.csv")
print("btc_validation.csv")
print("btc_test.csv")
