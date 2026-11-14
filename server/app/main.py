from fastapi import FastAPI, HTTPException, status

from server.app.model_service import predict_price
from server.app.schemas import PredictionRequest, PredictionResponse


app = FastAPI(
    title="AutoWorth-AI Prediction API",
    version="1.0.0",
    description="API for predicting used-car selling prices.",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Confirm that the API service is running."""
    return {"status": "ok"}


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
)
def create_prediction(request: PredictionRequest) -> PredictionResponse:
    """Return a used-car price prediction for validated vehicle details."""
    try:
        predicted_price = predict_price(request)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The prediction model is unavailable.",
        ) from error

    return PredictionResponse(predicted_selling_price=predicted_price)