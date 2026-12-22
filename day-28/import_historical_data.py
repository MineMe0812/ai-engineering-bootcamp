
import pandas as pd

from datetime import timezone
from sqlalchemy.dialects.postgresql import insert

from database import SessionLocal
from market_models import OHLCVCandle


# Load historical CSV
df = pd.read_csv(
    "data/btc_5m_historical.csv",
    parse_dates=["timestamp"],
)

rows = []

for candle in df.to_dict(orient="records"):
    timestamp = candle["timestamp"]

    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(
            tzinfo=timezone.utc
        )

    rows.append({
        "exchange": "binance",
        "symbol": "BTC/USDT",
        "timeframe": "5m",
        "timestamp": timestamp,
        "open": float(candle["open"]),
        "high": float(candle["high"]),
        "low": float(candle["low"]),
        "close": float(candle["close"]),
        "volume": float(candle["volume"]),
    })


# Insert in batches
batch_size = 1000

with SessionLocal() as session:

    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]

        candle_insert = insert(OHLCVCandle).values(batch)

        statement = candle_insert.on_conflict_do_update(
            constraint="uq_ohlcv_candle",
            set_={
                "open": candle_insert.excluded.open,
                "high": candle_insert.excluded.high,
                "low": candle_insert.excluded.low,
                "close": candle_insert.excluded.close,
                "volume": candle_insert.excluded.volume,
            },
        )

        session.execute(statement)

    session.commit()

print(f"Imported {len(rows)} BTC 5-minute candles.")
