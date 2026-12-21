from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
from database import get_session
from models import User, Prediction

app = FastAPI(title="Prediction History API")

class PredictionCreate(BaseModel):
    prediction: Literal["UP", "DOWN", "SIDEWAYS"]
    confidence: float = Field(ge=0.0, le=1.0)

class PredictionResponse(BaseModel):
    id: int
    prediction: str
    confidence: float

    model_config = ConfigDict(from_attributes=True)


class UserHistoryResponse(BaseModel):
    username: str
    predictions: list[PredictionResponse]

    model_config = ConfigDict(from_attributes=True)


@app.get(
    "/users/{username}/predictions",
    response_model=UserHistoryResponse
)
def get_user_predictions(
    username: str,
    session: Session = Depends(get_session)
):
    statement = (
        select(User)
        .options(selectinload(User.predictions))
        .where(User.username == username)
    )

    user = session.scalars(statement).first()

    if user is None:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    return user

@app.post("/users/{username}/predictions")
def create_prediction(
    username: str,
    data: PredictionCreate,
    session: Session = Depends(get_session)
):
    user = session.scalars(
        select(User).where(User.username == username)
    ).first()

    if user is None:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    prediction = Prediction(
        prediction=data.prediction,
        confidence=data.confidence,
        user_id=user.id
    )

    session.add(prediction)
    session.commit()
    session.refresh(prediction)

    return {
        "message": "Prediction saved",
        "id": prediction.id,
        "prediction": prediction.prediction,
        "confidence": prediction.confidence
    }