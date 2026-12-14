transactions = [
    {"type": "BUY", "coin": "BTC", "amount": 0.5},
    {"type": "SELL", "coin": "ETH", "amount": 2},
    {"type": "BUY", "coin": "SOL", "amount": 10}
]

for transaction in transactions:
    transaction_type = transaction['type'].lower()
    coin = transaction['coin'].upper()
    print(f"Transaction: {transaction_type} | Coin: {coin} | Amount: {transaction['amount']}")