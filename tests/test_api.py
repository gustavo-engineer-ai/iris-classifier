from fastapi.testclient import TestClient

from src.api.main import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_endpoint_valid_and_low_confidence() -> None:
    with TestClient(app) as client:
        valid_payload = {
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        }
        response = client.post("/predict", json=valid_payload)
        assert response.status_code == 200
        body = response.json()
        assert body["predicted_species"] == "setosa"
        assert body["low_confidence"] is False

        borderline_payload = {
            "sepal_length": 6.0,
            "sepal_width": 2.7,
            "petal_length": 5.1,
            "petal_width": 1.6,
        }
        border_response = client.post("/predict", json=borderline_payload)
        assert border_response.status_code == 200
        assert border_response.json()["low_confidence"] is True


def test_predict_endpoint_rejects_invalid_payload() -> None:
    with TestClient(app) as client:
        invalid_payload = {
            "sepal_length": -5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        }
        response = client.post("/predict", json=invalid_payload)
        assert response.status_code == 422
