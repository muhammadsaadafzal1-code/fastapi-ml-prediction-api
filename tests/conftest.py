import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def sample_house() -> dict:
    return {
        "area_sqft": 2700,
        "bedrooms": 4,
        "bathrooms": 3,
        "age_years": 5,
        "distance_to_city_km": 8.5,
        "has_garage": True,
    }
