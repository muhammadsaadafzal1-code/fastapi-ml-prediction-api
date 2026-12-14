"""Pydantic request/response schemas with range validation."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.data import FEATURE_NAMES


class HouseFeatures(BaseModel):
    area_sqft: float = Field(..., gt=0, le=50_000, examples=[2700])
    bedrooms: int = Field(..., ge=1, le=20, examples=[4])
    bathrooms: int = Field(..., ge=1, le=15, examples=[3])
    age_years: float = Field(..., ge=0, le=150, examples=[5])
    distance_to_city_km: float = Field(..., ge=0, le=200, examples=[8.5])
    has_garage: bool = Field(..., examples=[True])

    def to_feature_vector(self) -> list[float]:
        values = {
            "area_sqft": self.area_sqft,
            "bedrooms": float(self.bedrooms),
            "bathrooms": float(self.bathrooms),
            "age_years": self.age_years,
            "distance_to_city_km": self.distance_to_city_km,
            "has_garage": 1.0 if self.has_garage else 0.0,
        }
        return [values[name] for name in FEATURE_NAMES]


class PredictionResponse(BaseModel):
    predicted_price_pkr: float
    predicted_price_million_pkr: float
    model_name: str
    model_version: str
    input: HouseFeatures


class BatchPredictionRequest(BaseModel):
    houses: list[HouseFeatures] = Field(..., min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int
