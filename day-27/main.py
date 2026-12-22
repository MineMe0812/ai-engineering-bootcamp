from fastapi import FastAPI, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload
from pydantic import BaseModel, ConfigDict

from database import SessionLocal
from models import Prediction

from typing import Literal
from pydantic import Field
from fastapi import HTTPException
from models import User, CryptoAsset
from sqlalchemy import select, and_

app = FastAPI(title="AI Prediction Platform")


def get_session():
    with SessionLocal() as session:
        yield session


class PredictionResponse(BaseModel):
    id: int
    prediction: str
    confidence: float
    created_at: str
    model_config = ConfigDict(from_attributes=True)


class PredictionDetailResponse(PredictionResponse):
    username: str
    asset_symbol: str

class PredictionCreate(BaseModel):
    asset_symbol: str
    prediction: Literal["UP", "DOWN", "SIDEWAYS"]
    confidence: float = Field(ge=0.0, le=1.0)


@app.get("/predictions", response_model=list[PredictionDetailResponse])
def get_predictions(
        skip: int = Query(default=0, ge=0),
        limit: int = Query(default=20, ge=1, le=100),
        session: Session = Depends(get_session)
    ):
    statement = (
        select(Prediction)
        .options(
            selectinload(Prediction.user),
            selectinload(Prediction.asset)
        )
        .order_by(Prediction.id.asc())
    )

    statement = statement.offset(skip).limit(limit)

    predictions = session.scalars(statement).all()

    return [
        {
            "id": item.id,
            "prediction": item.prediction,
            "confidence": item.confidence,
            "created_at": item.created_at.isoformat(),
            "username": item.user.username,
            "asset_symbol": item.asset.symbol,
        }
        for item in predictions
    ]

@app.get("/predictions/{symbol}", response_model=list[PredictionDetailResponse])
def get_predictions_by_asset(
    symbol: str,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    session: Session = Depends(get_session)
):
    statement = (
        select(Prediction)
        .join(Prediction.asset)
        .options(
            selectinload(Prediction.user),
            selectinload(Prediction.asset)
        )
        .where(Prediction.asset.has(symbol=symbol.upper())) 
        .order_by(Prediction.id.asc())
        .offset(skip)
        .limit(limit)
    )

    predictions = session.scalars(statement).all()

    return [
        {
            "id": item.id,
            "prediction": item.prediction,
            "confidence": item.confidence,
            "created_at": item.created_at.isoformat(),
            "username": item.user.username,
            "asset_symbol": item.asset.symbol,
        }
        for item in predictions
    ]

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

    asset = session.scalars(
        select(CryptoAsset).where(
            CryptoAsset.symbol == data.asset_symbol.upper()
        )
    ).first()

    if asset is None:
        raise HTTPException(
            status_code=404,
            detail="Crypto asset not found"
        )

    duplicate = session.scalars(
        select(Prediction).where(
            and_(
                Prediction.user_id == user.id,
                Prediction.asset_id == asset.id,
                Prediction.prediction == data.prediction,
                Prediction.confidence == data.confidence
            )
        )
    ).first()

    if duplicate:
        raise HTTPException(
            status_code=409,
            detail="Duplicate prediction already exists"
        )

    prediction = Prediction(
        user_id=user.id,
        asset_id=asset.id,
        prediction=data.prediction,
        confidence=data.confidence
    )

    try:
        session.add(prediction)
        session.commit()
        session.refresh(prediction)

    except Exception:
        session.rollback()
        raise

    return {
        "message": "Prediction saved successfully",
        "prediction_id": prediction.id,
        "asset": asset.symbol,
        "prediction": prediction.prediction,
        "confidence": prediction.confidence
    }