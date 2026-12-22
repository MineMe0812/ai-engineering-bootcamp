from database import SessionLocal
from models import User, CryptoAsset, Prediction

with SessionLocal() as session:
    user = session.query(User).filter_by(
        username="alice"
    ).first()

    btc = session.query(CryptoAsset).filter_by(
        symbol="BTC"
    ).first()

    prediction = Prediction(
        user_id=user.id,
        asset_id=btc.id,
        prediction="UP",
        confidence=0.97
    )

    session.add(prediction)
    session.commit()

    print("Prediction saved successfully!")
    print("Asset:", btc.symbol)
    print("Prediction:", prediction.prediction)
    print("Confidence:", prediction.confidence)