import ccxt

exchange = ccxt.binance({
    "enableRateLimit": True
})

trades = exchange.fetch_trades(
    "BTC/USDT",
    limit=5
)

for trade in trades:
    print(trade)