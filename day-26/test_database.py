from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from models import Base, User, Prediction

import pytest
from sqlalchemy.exc import IntegrityError


def test_create_user_and_prediction():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool
    )

    Base.metadata.create_all(test_engine)

    with Session(test_engine) as session:
        user = User(username="test_user")

        user.predictions.append(
            Prediction(
                prediction="UP",
                confidence=0.95
            )
        )

        session.add(user)
        session.commit()

        saved_user = session.scalars(
            select(User).where(User.username == "test_user")
        ).first()

        assert saved_user is not None
        assert len(saved_user.predictions) == 1
        assert saved_user.predictions[0].prediction == "UP"
        assert saved_user.predictions[0].confidence == 0.95

    test_engine.dispose()

def test_duplicate_username_rejected():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool
    )

    Base.metadata.create_all(test_engine)

    with Session(test_engine) as session:
        session.add(User(username="alice"))
        session.commit()

        session.add(User(username="alice"))

        with pytest.raises(IntegrityError):
            session.commit()

        session.rollback()

    test_engine.dispose()