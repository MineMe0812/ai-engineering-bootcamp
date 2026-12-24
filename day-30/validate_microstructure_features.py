
import pandas as pd

FILE = "data/btc_microstructure_features.csv"

df = pd.read_csv(FILE)
df["interval_end"] = pd.to_datetime(
    df["interval_end"], utc=True
)

df = df.sort_values("interval_end").reset_index(drop=True)

df["gap_seconds"] = (
    df["interval_end"].diff().dt.total_seconds()
)

print("=" * 55)
print("MICROSTRUCTURE TIME VALIDATION")
print("=" * 55)

print("\nInterval gaps:")
print(df["gap_seconds"].value_counts().sort_index())

print("\nGap statistics:")
print(df["gap_seconds"].describe())

print("\nMissing values:")
print(df.isna().sum())

print("\nDuplicate timestamps:")
print(df["interval_end"].duplicated().sum())

print("\nChronological order:")
print(df["interval_end"].is_monotonic_increasing)
