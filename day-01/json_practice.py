import json

coin = {
    "name": "Bitcoin",
    "symbol": "BTC",
    "price": 95000,
    "active": True
}

json_data = json.dumps(coin)
print(json_data)

json_data = '{"name": "Ethereum", "symbol": "ETH", "price": 3000}'
coin = json.loads(json_data)
print('Name', coin["name"])
print('Symbol', coin["symbol"])
print('Price', coin["price"])


transactions = [
    {"type": "BUY", "coin": "BTC", "amount": 0.5},
    {"type": "SELL", "coin": "ETH", "amount": 2},
    {"type": "BUY", "coin": "SOL", "amount": 10}
]

transactions.append({"type": "BUY", "coin": "BNB", "amount": 5})

with open("my_crypto.json", "w") as file:
    json.dump(transactions, file, indent=4)

with open("my_crypto.json", "r") as file:
    transactions = json.load(file)

print('Transactions Length', len(transactions))