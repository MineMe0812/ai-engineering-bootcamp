from database import SessionLocal
from models import CryptoAsset

assets = [
    CryptoAsset(symbol="BTC", name="Bitcoin"),
    CryptoAsset(symbol="ETH", name="Ethereum"),
    CryptoAsset(symbol="SOL", name="Solana"),
]

with SessionLocal() as session:
    for asset in assets:
        session.add(asset)

    session.commit()

    print("Crypto assets saved successfully!")

    for asset in session.query(CryptoAsset).all():
        print(asset.id, asset.symbol, asset.name)