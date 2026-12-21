from sqlalchemy.orm import Session

from database import engine
from models import User, Prediction

with Session(engine) as session:
    user = User(username="alice")

    user.predictions = [
        Prediction(prediction="UP", confidence=0.97),
        Prediction(prediction="DOWN", confidence=0.85),
        Prediction(prediction="UP", confidence=0.99),
    ]

    session.add(user)
    session.commit()

    print(f"User ID: {user.id}")

    for prediction in user.predictions:
        print(
            f"Prediction ID: {prediction.id} | "
            f"{prediction.prediction} | "
            f"Confidence: {prediction.confidence}"
        )