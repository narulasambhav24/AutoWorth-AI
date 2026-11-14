import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from server.app.main import app


client = TestClient(app)

VALID_REQUEST = {
    "brand": "Maruti",
    "model": "Swift",
    "vehicle_age": 5,
    "km_driven": 45000,
    "seller_type": "Individual",
    "fuel_type": "Petrol",
    "transmission_type": "Manual",
    "mileage": 21.0,
    "engine": 1197,
    "max_power": 81.8,
    "seats": 5,
}


class TestPredictionAPI(unittest.TestCase):
    def test_health_check_returns_ok(self) -> None:
        response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    @patch("server.app.main.predict_price", return_value=431631.87)
    def test_predict_returns_price(self, mock_predict_price) -> None:
        response = client.post("/predict", json=VALID_REQUEST)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"predicted_selling_price": 431631.87},
        )
        mock_predict_price.assert_called_once()

    def test_predict_rejects_invalid_vehicle_age(self) -> None:
        invalid_request = {**VALID_REQUEST, "vehicle_age": -1}

        response = client.post("/predict", json=invalid_request)

        self.assertEqual(response.status_code, 422)

    @patch(
        "server.app.main.predict_price",
        side_effect=FileNotFoundError("Model not found"),
    )
    def test_predict_returns_503_when_model_is_unavailable(
        self,
        mock_predict_price,
    ) -> None:
        response = client.post("/predict", json=VALID_REQUEST)

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json(),
            {"detail": "The prediction model is unavailable."},
        )
        mock_predict_price.assert_called_once()


if __name__ == "__main__":
    unittest.main()