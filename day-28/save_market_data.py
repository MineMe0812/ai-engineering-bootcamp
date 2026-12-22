
import ccxt

from sqlalchemy.dialects.postgresql import insert

from database import SessionLocal
from market_models import OHLCVCandle
from datetime import datetime, timezone

exchange = ccxt.binance()

symbols = ["BTC/USDT"]
timeframe = "1h"

rows = []

for symbol in symbols:
    candles = exchange.fetch_ohlcv(
        symbol,
        timeframe=timeframe,
        limit=500
    )

    for candle in candles:
        timestamp, open_price, high, low, close, volume = candle

        rows.append({
            "exchange": "binance",
            "symbol": symbol,
            "timeframe": timeframe,
            "timestamp": datetime.fromtimestamp(
                timestamp / 1000,
                tz=timezone.utc
            ),
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        })


with SessionLocal() as session:
    
    candle_insert = insert(OHLCVCandle).values(rows)

    statement = candle_insert.on_conflict_do_update(
        constraint="uq_ohlcv_candle",
        set_={
            "open": candle_insert.excluded.open,
            "high": candle_insert.excluded.high,
            "low": candle_insert.excluded.low,
            "close": candle_insert.excluded.close,
            "volume": candle_insert.excluded.volume,
        }
    )


    result = session.execute(statement)
    session.commit()

    print("Market data saved successfully!")
    print("New candles inserted:", result.rowcount)
