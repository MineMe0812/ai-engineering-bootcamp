from sqlalchemy import select
from sqlalchemy.orm import Session

from database import engine
from models import Prediction

with Session(engine) as session:
    statement = select(Prediction)

    predictions = session.scalars(statement).all()

    for prediction in predictions:
        print(
            f"ID: {prediction.id} | "
            f"Prediction: {prediction.prediction} | "
            f"Confidence: {prediction.confidence}"
        )