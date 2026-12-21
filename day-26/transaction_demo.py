from sqlalchemy.orm import Session

from database import engine
from models import User, Prediction

with Session(engine) as session:
    try:
        user = User(username="bob")

        user.predictions = [
            Prediction(prediction="UP", confidence=0.95),
            Prediction(prediction="DOWN", confidence=0.88),
        ]

        session.add(user)
        raise ValueError("Simulated failure")

        print("Transaction committed!")

    except Exception:
        session.rollback()
        print("Transaction rolled back!")
        raise