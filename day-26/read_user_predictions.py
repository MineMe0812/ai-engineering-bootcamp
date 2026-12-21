from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from database import engine
from models import User

with Session(engine) as session:
    statement = (
        select(User)
        .options(selectinload(User.predictions))
        .where(User.username == "alice")
    )

    user = session.scalars(statement).first()

    if user:
        print(f"User: {user.username}")
        print("Prediction history:")

        for prediction in user.predictions:
            print(
                f"{prediction.prediction} "
                f"- Confidence: {prediction.confidence}"
            )
    else:
        print("User not found.")