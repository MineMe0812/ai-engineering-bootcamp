transactions = [
    {"type": "buy", "coin": "BTC", "amount": 0.5},
    {"type": "sell", "coin": "ETH", "amount": 2.0},
    {"type": "buy", "coin": "BTC", "amount": 0.2},
    {"type": "buy", "coin": "SOL", "amount": 10},
    {"type": "sell", "coin": "BTC", "amount": 0.1},
    {"type": "buy", "coin": "ETH", "amount": 1.5},
    {"type": "sell", "coin": "SOL", "amount": 3},
    {"type": "buy", "coin": "BNB", "amount": 5}
]

total_buy_count = 0
total_sell_count = 0

totals = {}

for key, transaction in transactions:
    if transaction["type"] == "buy":
        total_buy_count += 1
    elif transaction["type"] == "sell":
        total_sell_count += 1

    coin = transaction["coin"]
    totals.setdefault(coin, {"buy": 0, "sell": 0})  
    
    transaction_type = transaction["type"]
    amount = transaction["amount"]
    totals[coin][transaction_type] += amount
    

print('Total transactions:', len(transactions))
print('Total buy count:', total_buy_count)
print('Total sell count:', total_sell_count)

for coin, values in totals.items():
    print(f'{coin}:')
    print(f' Bought: {values["buy"]}')
    print(f' Sold: {values["sell"]}')
    print(f' Net: {values["buy"] - values["sell"]}')
