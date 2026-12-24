
import pandas as pd

df = pd.read_csv("data/btc_microstructure.csv")

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True
)

print("MICROSTRUCTURE DATASET REPORT")
print("=" * 55)

print(f"Total observations: {len(df)}")
print(f"Missing values: {df.isna().sum().sum()}")
print(f"Duplicate timestamps: {df['timestamp'].duplicated().sum()}")

print("\nTime Coverage")
print("=" * 55)

print("First:", df["timestamp"].min())
print("Last: ", df["timestamp"].max())

intervals = df["timestamp"].diff().dt.total_seconds()

gaps = df.loc[
    intervals > 15,
    ["timestamp"]
].copy()

gaps["gap_seconds"] = intervals[intervals > 15]

print("\nLarge Collection Gaps")
print("=" * 55)
print(gaps.to_string(index=False))

print("\nCollection Intervals")
print("=" * 55)

print(f"Average:  {intervals.mean():.2f} seconds")
print(f"Median:   {intervals.median():.2f} seconds")
print(f"90th pct:  {intervals.quantile(0.90):.2f} seconds")
print(f"Minimum:  {intervals.min():.2f} seconds")
print(f"Maximum:  {intervals.max():.2f} seconds")

print("\nFeature Statistics")
print("=" * 55)

columns = [
    "mid_price",
    "spread_bps",
    "order_book_imbalance",
    "trade_imbalance",
    "total_trade_volume"
]

print(
    df[[
        "best_bid",
        "best_ask",
        "mid_price",
        "bid_ask_spread",
        "spread_bps",
    ]].describe().to_string()
)
