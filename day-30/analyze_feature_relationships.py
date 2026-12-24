import pandas as pd

df = pd.read_csv("data/btc_microstructure.csv")

features = [
    "mid_price",
    "spread_bps",
    "order_book_imbalance",
    "trade_imbalance",
    "total_trade_volume",
]

print("FEATURE CORRELATION MATRIX")
print("=" * 60)

print(
    df[features]
    .corr()
    .round(3)
)