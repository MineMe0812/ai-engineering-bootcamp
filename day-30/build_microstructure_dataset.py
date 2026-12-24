import pandas as pd

# Load observations
df = pd.read_csv("data/btc_microstructure.csv")

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True
)

df = df.sort_values("timestamp").reset_index(drop=True)

# Find the nearest observation at or after 10 seconds
target_times = df["timestamp"] + pd.Timedelta(seconds=10)

future = pd.merge_asof(
    pd.DataFrame({"target_time": target_times}).sort_values("target_time"),
    df[["timestamp", "mid_price"]].rename(
        columns={
            "timestamp": "future_timestamp",
            "mid_price": "future_mid_price"
        }
    ).sort_values("future_timestamp"),
    left_on="target_time",
    right_on="future_timestamp",
    direction="forward",
    tolerance=pd.Timedelta(seconds=2)
)

df["future_timestamp"] = future["future_timestamp"]
df["future_mid_price"] = future["future_mid_price"]

df["label_delay_seconds"] = (
    df["future_timestamp"] - target_times
).dt.total_seconds()

df["future_return_10s"] = (
    df["future_mid_price"] / df["mid_price"]
) - 1

df["target_10s"] = (
    df["future_return_10s"] > 0
).astype("Int64")

df.loc[
    df["future_return_10s"].isna(),
    "target_10s"
] = pd.NA

# Remove observations without valid future labels
dataset = df.dropna(
    subset=["future_return_10s", "target_10s"]
).copy()

print("\nLabel Delay Statistics")
print(df["label_delay_seconds"].describe())

print("\nNegative label delays:")
print((df["label_delay_seconds"] < 0).sum())

print("\nTarget Distribution")
print(dataset["target_10s"].value_counts())

print("\nTarget Percentages")
print(
    dataset["target_10s"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

output_file = "data/btc_microstructure_labeled.csv"

dataset.to_csv(output_file, index=False)

print(f"\nSaved labeled dataset: {output_file}")