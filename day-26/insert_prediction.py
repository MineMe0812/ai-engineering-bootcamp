from sqlalchemy.orm import Session

from database import engine
from models import Prediction

with Session(engine) as session:
    prediction = Prediction(
        prediction="UP",
        confidence=0.97
    )

    session.add(prediction)
    session.commit()

    print("Prediction saved!")
    print(f"ID: {prediction.id}")