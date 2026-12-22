
import ccxt
import pandas as pd

exchange = ccxt.binance()

symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]

all_data = []

for symbol in symbols:
    candles = exchange.fetch_ohlcv(
        symbol,
        timeframe="1h",
        limit=500
    )

    df = pd.DataFrame(
        candles,
        columns=[
            "timestamp", "open", "high",
            "low", "close", "volume"
        ]
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        unit="ms",
        utc=True
    )

    df["symbol"] = symbol

    all_data.append(df)

market_data = pd.concat(
    all_data,
    ignore_index=True
)

print(market_data)
print("\nRows per asset:")
print(market_data.groupby("symbol").size())
