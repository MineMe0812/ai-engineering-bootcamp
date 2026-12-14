import pandas as pd

# prices = pd.Series([95000, 3000, 150])

# print(prices)
# print(type(prices))

# data = {
#     "coin": ["BTC", "ETH", "SOL", "BNB", "DOGE"],
#     "price": [95000, 3000, 150, 600, 0.15],
#     "volume": [1200, 1500, 1800, 900, 2500]
# }

# df = pd.DataFrame(data)

# print(df[df["price"] > 500])
# print(df[df["volume"] > 1000])
# print(df[(df["price"] > 100) & (df["volume"] > 1000)])
# print(df[(df["price"] < 1) | (df["volume"] > 2000)])
# print(df[df["price"] > 500]["coin"])

# print(df.sort_values(by="price"))
# print(df.sort_values(by="price", ascending=False))
# print(df.sort_values(by="volume", ascending=False))


# df = pd.read_csv("crypto_data.csv")
# print(df.head(3))
# print(df["price"].mean())
# print(df.loc[df["price"].idxmax(), "coin"])

# data = {
#     "coin": ["BTC", "ETH", "SOL", "BNB"],
#     "price": [95000, None, 150, 600],
#     "volume": [1200, 1500, None, 900]
# }

# df = pd.DataFrame(data)


# print("Missing values:")
# print(df.isnull().sum())

# print("\nRemove missing rows:")
# print(df.dropna())

# print("\nReplace missing prices:")
# df["price"] = df["price"].fillna(0)
# print(df)

# average_volume = df["volume"].mean()
# df["volume"] = df["volume"].fillna(average_volume)

# print("\nReplace missing volumes:")
# print(df)


prices = pd.Series([100, None, 300, None, 500])

prices = prices.fillna(0)

print(prices.mean())