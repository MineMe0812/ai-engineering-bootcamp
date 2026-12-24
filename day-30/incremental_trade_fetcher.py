import ccxt
import time

exchange = ccxt.binance({
    "enableRateLimit": True
})

symbol = "BTC/USDT"
last_trade_id = None


def fetch_new_trades():
    global last_trade_id

    if last_trade_id is None:
        trades = exchange.fetch_trades(
            symbol,
            limit=1000
        )
    else:
        trades = exchange.fetch_trades(
            symbol,
            limit=1000,
            params={
                "fromId": last_trade_id + 1
            }
        )

    if not trades:
        return []

    trades = sorted(
        trades,
        key=lambda trade: int(trade["id"])
    )

    new_trades = []

    for trade in trades:
        trade_id = int(trade["id"])

        if last_trade_id is None or trade_id > last_trade_id:
            new_trades.append(trade)
            last_trade_id = trade_id

    return new_trades


while True:
    try:
        trades = fetch_new_trades()

        if trades:
            buy_volume = sum(
                t["amount"] for t in trades
                if t["side"] == "buy"
            )

            sell_volume = sum(
                t["amount"] for t in trades
                if t["side"] == "sell"
            )

            print(
                f"New trades: {len(trades)} | "
                f"First ID: {trades[0]['id']} | "
                f"Last ID: {trades[-1]['id']} | "
                f"Volume: {buy_volume + sell_volume:.6f} BTC"
            )
        else:
            print("No new trades.")

        time.sleep(2)

    except KeyboardInterrupt:
        print("\nFetcher stopped.")
        break

    except ccxt.NetworkError as error:
        print("Network error:", error)
        time.sleep(5)

    except ccxt.ExchangeError as error:
        print("Exchange error:", error)
        time.sleep(10)