
def calculate_value(price, quantity):
    return price * quantity

coins = [
    {"name": "BTC", "price": 95000, "quantity": 0.5},
    {"name": "ETH", "price": 3000, "quantity": 2},
    {"name": "SOL", "price": 150, "quantity": 10},
]

def calculate_total(coins):
    total = 0
    for coin in coins:
        if coin['name'] in ['BTC', 'ETH']:
            value = calculate_value(coin["price"], coin["quantity"])
            total += value
    return total


print('total', calculate_total(coins))