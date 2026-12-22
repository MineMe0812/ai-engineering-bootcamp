from database import SessionLocal
from models import User

with SessionLocal() as session:
    user = User(
        username="alice",
        email="alice@example.com"
    )

    session.add(user)
    session.commit()

    print(f"User created: {user.id} - {user.username}")