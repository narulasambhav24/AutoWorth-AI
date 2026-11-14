# Milestone 8: Prediction Backend

## Purpose

The AutoWorth-AI prediction backend exposes the finalized used-car price model through a FastAPI service.

## Model

The API uses `ml/models/autoworth_final_model.joblib`.

This artifact contains both the selected 150-tree Random Forest regressor and its fitted preprocessing pipeline. The API does not repeat scaling, encoding, or brand normalization independently.

## Run locally

From the project root, activate the virtual environment and run:

```powershell
python -m uvicorn server.app.main:app --reload
```

Open the interactive API documentation at `http://127.0.0.1:8000/docs`.

## Endpoints

### `GET /health`

Returns:

```json
{
  "status": "ok"
}
```

### `POST /predict`

Accepts the 11 raw model features:

- `brand`
- `model`
- `vehicle_age`
- `km_driven`
- `seller_type`
- `fuel_type`
- `transmission_type`
- `mileage`
- `engine`
- `max_power`
- `seats`

Returns:

```json
{
  "predicted_selling_price": 431631.87
}
```

## Validation and error handling

Pydantic validates required fields, categorical values, and supported numeric ranges. Same-year vehicles with `vehicle_age: 0` are valid. Brand and model remain free text because the fitted encoder can safely handle unseen categories.

Invalid request data returns HTTP 422. If the final model artifact is unavailable, the prediction endpoint returns HTTP 503.

## Tests

Run API tests from the project root:

```powershell
python -m unittest discover -s tests -v
```

The tests cover the health endpoint, successful prediction response, request validation, and unavailable-model handling. Endpoint tests mock the model call so they run quickly; the real model pipeline was also verified with a manual prediction.
