from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    """The 11 raw vehicle features required by the saved ML pipeline."""

    model_config = ConfigDict(str_strip_whitespace=True)

    brand: str = Field(min_length=1, max_length=100)
    model: str = Field(min_length=1, max_length=150)

    vehicle_age: int = Field(
        ge=0,
        le=29,
        description="Vehicle age in years. Zero represents a same-year vehicle.",
    )
    km_driven: int = Field(
        ge=0,
        le=1_325_000,
        description="Total kilometres driven.",
    )
    seller_type: Literal["Dealer", "Individual", "Trustmark Dealer"]
    fuel_type: Literal["CNG", "Diesel", "Electric", "LPG", "Petrol"]
    transmission_type: Literal["Automatic", "Manual"]

    mileage: float = Field(gt=0, le=33.54, description="Fuel mileage.")
    engine: int = Field(gt=0, le=6592, description="Engine displacement in cc.")
    max_power: float = Field(gt=0, le=626, description="Maximum power.")
    seats: int = Field(ge=1, le=9)


class PredictionResponse(BaseModel):
    """Successful price-prediction response."""

    predicted_selling_price: float = Field(
        ge=0,
        description="Predicted used-car selling price in INR.",
    )