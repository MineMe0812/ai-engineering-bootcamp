import pandas as pd

df = pd.read_csv("crypto_market_data.csv")

# Create a copy so the original dataset stays unchanged
dirty_df = df.copy()

# Introduce missing values
dirty_df.loc[0, "price_change"] = None
dirty_df.loc[5, "volume_change"] = None

# Introduce duplicate rows
dirty_df = pd.concat(
    [dirty_df, dirty_df.iloc[[0, 1]]],
    ignore_index=True
)

cleaned_df = dirty_df.dropna()
print(cleaned_df.shape)

filled_df = dirty_df.copy()

filled_df["price_change"] = filled_df["price_change"].fillna(
    filled_df["price_change"].mean()
)

filled_df["volume_change"] = filled_df["volume_change"].fillna(
    filled_df["volume_change"].mean()
)

print(filled_df.isnull().sum())

filled_df = dirty_df.copy()

filled_df["price_change"] = filled_df["price_change"].fillna(
    filled_df["price_change"].mean()
)

filled_df["volume_change"] = filled_df["volume_change"].fillna(
    filled_df["volume_change"].mean()
)

print(filled_df.isnull().sum())