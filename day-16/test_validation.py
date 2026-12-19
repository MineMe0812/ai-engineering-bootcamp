from pydantic import ValidationError
from main import MarketData

try:
    data = MarketData(
        price_change=0.02,
        volume_change=0.15,
        volatility=-0.5,
        price_volume_interaction=0.003,
        absolute_price_change=0.02
    )
    print(data)

except ValidationError as error:
    print(error)