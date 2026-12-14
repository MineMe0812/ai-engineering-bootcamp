transactions = [
    {"type": "BUY", "coin": "BTC", "amount": 0.5},
    {"type": "SELL", "coin": "ETH", "amount": 2},
    {"type": "BUY", "coin": "SOL", "amount": 10}
]

with open("transactions.txt", "w") as file:
    for transaction in transactions:
        line = f"{transaction['type']},{transaction['coin']},{transaction['amount']}\n"
        file.write(line)

with open("transactions.txt", "r") as file:
    content = file.read()

print(content)

with open("transactions.txt", "a") as file:
    file.write("BUY BNB 5\n")

with open("transactions.txt", "r") as file:
    for line in file:
        print(line.strip())