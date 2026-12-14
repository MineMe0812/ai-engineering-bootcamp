import pandas as pd

data = {
    "coin": ["BTC", "ETH", "BTC", "ETH", "BTC", "SOL"],
    "type": ["BUY", "BUY", "SELL", "SELL", "BUY", "BUY"],
    "amount": [0.5, 2.0, 0.1, 0.5, 0.2, 10]
}

df = pd.DataFrame(data)


print(df.groupby("coin")["amount"].sum())
print(df.groupby("coin")["amount"].mean())
print(df.groupby("coin")["amount"].count())
print(df[df["type"] == "BUY"].groupby("coin")["amount"].sum())
print(df[df["type"] == "SELL"].groupby("coin")["amount"].sum())

