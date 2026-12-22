import pandas as pd

df = pd.read_csv("data/market_features.csv")

print("Shape:", df.shape)
print("\nAssets:")
print(df["symbol"].value_counts())

print("\nMissing values:")
print(df.isna().sum())

print("\nFeature columns:")
print(df.columns.tolist())