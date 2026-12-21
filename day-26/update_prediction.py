from sqlalchemy import select
from sqlalchemy.orm import Session

from database import engine
from models import Prediction

with Session(engine) as session:
    statement = select(Prediction).where(Prediction.id == 1)

    prediction = session.scalars(statement).first()

    if prediction:
        prediction.confidence = 0.99
        session.commit()
        print("Prediction updated!")
        print(f"New confidence: {prediction.confidence}")
    else:
        print("Prediction not found.")