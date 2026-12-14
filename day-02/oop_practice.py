class Transaction:
    def __init__(self, transaction_type, coin, amount):
        self.transaction_type = transaction_type
        self.coin = coin
        self.amount = amount

    
    def display(self):
        print(f"{self.transaction_type} {self.coin} {self.amount}")

    
    def get_value(self, price):
        value = self.amount * price
        return value
    
    
    def is_buy(self):
        return self.transaction_type.lower() == 'buy'

    def is_sell(self):
        return self.transaction_type.lower() == 'sell'


transaction1 = Transaction('BUY', 'BTC', 0.5)
transaction2 = Transaction('SELL', 'ETH', 2.0)

value1 = transaction1.get_value(90000)
print(f"value: {value1}")
