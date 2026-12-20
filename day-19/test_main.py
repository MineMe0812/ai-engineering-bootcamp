from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Crypto Trend Prediction API"
    }

def test_predict():
    response = client.post(
        "/predict",
        json={
            "price_change": 0.02,
            "volume_change": 0.15,
            "volatility": 0.5,
            "price_volume_interaction": 0.003,
            "absolute_price_change": 0.02
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in ["UP", "DOWN", "SIDEWAYS"]
    assert 0 <= data["confidence"] <= 1

def test_predict_invalid_input():
    response = client.post(
        "/predict",
        json={
            "price_change": 0.02,
            "volume_change": 0.15,
            "volatility": -0.5,
            "price_volume_interaction": 0.003,
            "absolute_price_change": 0.02
        }
    )

    assert response.status_code == 422

def test_predict_response_structure():
    response = client.post(
        "/predict",
        json={
            "price_change": 0.02,
            "volume_change": 0.15,
            "volatility": 0.5,
            "price_volume_interaction": 0.003,
            "absolute_price_change": 0.02
        }
    )

    data = response.json()

    assert set(data.keys()) == {"prediction", "confidence"}
    assert isinstance(data["prediction"], str)
    assert isinstance(data["confidence"], float)