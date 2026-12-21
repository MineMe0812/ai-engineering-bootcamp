from sqlalchemy import inspect

from database import engine
from models import Prediction

for index in Prediction.__table__.indexes:
    index.create(bind=engine, checkfirst=True)

inspector = inspect(engine)

indexes = inspector.get_indexes("predictions")

for index in indexes:
    print(index["name"])