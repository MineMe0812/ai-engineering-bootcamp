from sqlalchemy import select
from sqlalchemy.orm import selectinload

from database import SessionLocal
from models import Prediction

with SessionLocal() as session:
    statement = (
        select(Prediction)
        .options(
            selectinload(Prediction.user),
            selectinload(Prediction.asset)
        )
    )

    predictions = session.scalars(statement).all()

    for item in predictions:
        print(f"User: {item.user.username}")
        print(f"Asset: {item.asset.symbol}")
        print(f"Prediction: {item.prediction}")
        print(f"Confidence: {item.confidence}")
        print(f"Created at: {item.created_at}")
        print("-" * 30)