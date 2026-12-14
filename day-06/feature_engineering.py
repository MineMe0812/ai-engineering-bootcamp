import pandas as pd
import numpy as np

df = pd.read_csv("crypto_market_data.csv")

df['price_volume_interaction'] = df["price_change"] * df["volume_change"]
df['absolute_price_change'] = df["price_change"].abs()
df["market_activity"] = np.where(
    df["volume_change"] > 0,
    "HIGH",
    "LOW"
)


print(df.head(10))