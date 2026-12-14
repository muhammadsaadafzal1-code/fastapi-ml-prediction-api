"""FastAPI application serving house-price predictions."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.model import load_model, predict_price
from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HouseFeatures,
    PredictionResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, metadata = load_model()
    app.state.model = model
    app.state.metadata = metadata
    yield


app = FastAPI(
    title="House Price Prediction API",
    description=(
        "Serves a scikit-learn gradient-boosting regression model that "
        "estimates house prices (PKR) from property features. Trained on a "
        "documented synthetic dataset — see the README for limitations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _predict(request: Request, house: HouseFeatures) -> PredictionResponse:
    price = predict_price(request.app.state.model, house.to_feature_vector())
    metadata = request.app.state.metadata
    return PredictionResponse(
        predicted_price_pkr=round(price, 2),
        predicted_price_million_pkr=round(price / 1_000_000, 3),
        model_name=metadata["model_name"],
        model_version=metadata["model_version"],
        input=house,
    )


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "service": "House Price Prediction API",
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model-info",
        "predict": "POST /predict",
    }


@app.get("/health", tags=["meta"])
def health(request: Request) -> dict:
    return {
        "status": "ok",
        "model_loaded": getattr(request.app.state, "model", None) is not None,
        "model_version": request.app.state.metadata["model_version"],
    }


@app.get("/model-info", tags=["meta"])
def model_info(request: Request) -> dict:
    """Training metadata: algorithm, features, dataset, held-out metrics."""
    return request.app.state.metadata


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(request: Request, house: HouseFeatures) -> PredictionResponse:
    return _predict(request, house)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["prediction"])
def predict_batch(request: Request, payload: BatchPredictionRequest) -> BatchPredictionResponse:
    predictions = [_predict(request, house) for house in payload.houses]
    return BatchPredictionResponse(predictions=predictions, count=len(predictions))
