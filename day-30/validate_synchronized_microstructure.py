
import pandas as pd

FILE = "data/btc_synchronized_microstructure.csv"

df = pd.read_csv(FILE)

df["interval_end"] = pd.to_datetime(
    df["interval_end"], utc=True
)

print("=" * 60)
print("SYNCHRONIZED MICROSTRUCTURE VALIDATION")
print("=" * 60)

# 1. Dataset size
print("\n1. DATASET SIZE")
print("Total intervals:", len(df))

# 2. Matching statistics
matched = df["order_book_matched"].astype(bool)

print("\n2. ORDER BOOK SYNCHRONIZATION")
print("Matched:", matched.sum())
print("Unmatched:", (~matched).sum())
print(
    "Match rate:",
    f"{matched.mean() * 100:.2f}%"
)

# 3. Duplicate timestamps
duplicates = df["interval_end"].duplicated().sum()

print("\n3. DUPLICATE TIMESTAMPS")
print("Duplicates:", duplicates)

# 4. Chronological order
chronological = df["interval_end"].is_monotonic_increasing

print("\n4. CHRONOLOGICAL ORDER")
print("Chronological:", chronological)

# 5. Interval consistency
intervals = (
    df["interval_end"]
    .diff()
    .dropna()
    .dt.total_seconds()
)

print("\n5. INTERVAL CONSISTENCY")
print("10-second intervals:", (intervals == 10).sum())
print("Unexpected intervals:", (intervals != 10).sum())
print("Largest interval:", intervals.max(), "seconds")

# 6. Missing trade features
trade_columns = [
    "trade_count",
    "total_volume",
    "trade_imbalance",
    "vwap",
]

print("\n6. TRADE FEATURE MISSING VALUES")

for col in trade_columns:
    print(f"{col}: {df[col].isna().sum()}")

# 7. Missing order book features in matched rows
book_columns = [
    "spread_bps",
    "order_book_imbalance",
    "snapshot_age_seconds",
]

print("\n7. ORDER BOOK FEATURE MISSING VALUES")

for col in book_columns:
    missing = df.loc[matched, col].isna().sum()
    print(f"{col}: {missing}")

# 8. Snapshot age
if "snapshot_age_seconds" in df.columns:
    ages = df.loc[matched, "snapshot_age_seconds"]

    print("\n8. SNAPSHOT AGE")
    print("Maximum:", ages.max())
    print("Average:", round(ages.mean(), 3))

    invalid_age = (
        (ages < 0) | (ages > 5)
    ).sum()

    print("Invalid ages (>5s or negative):", invalid_age)

# 9. Time coverage
print("\n9. TIME COVERAGE")
print("First:", df["interval_end"].min())
print("Last:", df["interval_end"].max())

print("\n" + "=" * 60)
print("VALIDATION FINISHED")
print("=" * 60)
