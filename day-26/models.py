from sqlalchemy import String, Float, ForeignKey, Index
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship
)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True)

    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="user"
    )

    email: Mapped[str | None] = mapped_column(
        String(120),
        nullable=True
    )


class Prediction(Base):
    __table_args__ = (
        Index("idx_prediction_user_id", "user_id"),
    )
    
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    prediction: Mapped[str] = mapped_column(String(20))
    confidence: Mapped[float] = mapped_column(Float)

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))

    user: Mapped["User"] = relationship(
        back_populates="predictions"
    )