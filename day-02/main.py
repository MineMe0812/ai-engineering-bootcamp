import crypto_utils

transactions = [
    {"type": "BUY", "coin": "BTC", "amount": 0.5},
    {"type": "SELL", "coin": "BTC", "amount": 0.1},
    {"type": "BUY", "coin": "ETH", "amount": 2},
    {"type": "SELL", "coin": "ETH", "amount": 0.5}
]

buy_total = crypto_utils.calculate_buy_total(transactions)
sell_total = crypto_utils.calculate_sell_total(transactions)

print(f"Total bought: {buy_total}")
print(f"Total sold: {sell_total}")