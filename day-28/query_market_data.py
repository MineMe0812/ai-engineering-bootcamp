from database import SessionLocal
from market_models import OHLCVCandle
from sqlalchemy import select, func

with SessionLocal() as session:
    ranked = (
        select(
            OHLCVCandle,
            func.row_number()
            .over(
                partition_by=OHLCVCandle.symbol,
                order_by=OHLCVCandle.timestamp.desc()
            )
            .label("row_num")
        )
        .subquery()
    )

    statement = select(ranked).where(ranked.c.row_num <= 5)

    results = session.execute(statement).all()

    for row in results:
        print(
            row.symbol,
            row.timestamp,
            row.close,
            row.volume
        )