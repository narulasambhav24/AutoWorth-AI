from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from server.app.schemas import PredictionRequest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "autoworth_final_model.joblib"


@lru_cache(maxsize=1)
def get_model():
    """Load the complete trained prediction pipeline once per API process."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Final model artifact was not found at: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_price(request: PredictionRequest) -> float:
    """Convert validated input to a DataFrame and return an INR prediction."""
    features = pd.DataFrame([request.model_dump()])
    prediction = get_model().predict(features)

    return round(float(prediction[0]), 2)