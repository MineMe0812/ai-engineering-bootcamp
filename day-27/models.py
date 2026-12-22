from datetime import datetime
from sqlalchemy import UniqueConstraint
from sqlalchemy import CheckConstraint
from sqlalchemy import (
    String,
    Float,
    ForeignKey,
    DateTime,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(
        String(50),
        unique=True
    )
    email: Mapped[str | None] = mapped_column(
        String(120),
        nullable=True
    )

    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="user"
    )


class CryptoAsset(Base):
    __tablename__ = "crypto_assets"

    id: Mapped[int] = mapped_column(primary_key=True)
    symbol: Mapped[str] = mapped_column(
        String(10),
        unique=True
    )
    name: Mapped[str] = mapped_column(String(50))

    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="asset"
    )


class Prediction(Base):
    __tablename__ = "predictions"

    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "asset_id",
            "prediction",
            "confidence",
            name="uq_prediction_duplicate"
        ),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1",
            name="ck_prediction_confidence_range"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id")
    )

    asset_id: Mapped[int] = mapped_column(
        ForeignKey("crypto_assets.id"),
        index=True
    )

    prediction: Mapped[str] = mapped_column(String(20))
    confidence: Mapped[float] = mapped_column(Float)

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow
    )

    user: Mapped["User"] = relationship(
        back_populates="predictions"
    )

    asset: Mapped["CryptoAsset"] = relationship(
        back_populates="predictions"
    )