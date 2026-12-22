from database import SessionLocal
from models import User

with SessionLocal() as session:
    try:
        user = User(
            username="transaction_test",
            email="test@example.com"
        )

        session.add(user)
        session.flush()

        print("User inserted inside transaction")

        raise ValueError("Simulated failure")

        session.commit()

    except Exception as error:
        session.rollback()
        print("Transaction rolled back:", error)

    finally:
        print("Transaction finished")