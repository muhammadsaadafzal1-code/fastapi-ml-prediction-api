import numpy as np

from app.data import FEATURE_NAMES, generate_dataset
from app.model import load_model, predict_price, save_model, train_model
from app.schemas import HouseFeatures


def test_dataset_is_deterministic_and_shaped():
    X1, y1 = generate_dataset(n_samples=100)
    X2, y2 = generate_dataset(n_samples=100)
    assert X1.shape == (100, len(FEATURE_NAMES))
    assert y1.shape == (100,)
    assert np.allclose(X1, X2)
    assert np.allclose(y1, y2)
    assert (y1 > 0).all()


def test_training_produces_reasonable_metrics():
    _, metadata = train_model(n_samples=1000)
    assert metadata["metrics"]["r2"] > 0.7
    assert metadata["metrics"]["mae_pkr"] > 0
    assert metadata["features"] == FEATURE_NAMES


def test_save_and_load_round_trip(tmp_path):
    model, metadata = train_model(n_samples=500)
    path = save_model(model, metadata, tmp_path / "model.joblib")
    loaded_model, loaded_metadata = load_model(path)
    assert loaded_metadata["model_version"] == metadata["model_version"]
    house = HouseFeatures(
        area_sqft=2700,
        bedrooms=4,
        bathrooms=3,
        age_years=5,
        distance_to_city_km=8.5,
        has_garage=True,
    )
    original = predict_price(model, house.to_feature_vector())
    restored = predict_price(loaded_model, house.to_feature_vector())
    assert restored == original
    assert restored > 0


def test_load_model_trains_when_artifact_missing(tmp_path):
    model, metadata = load_model(tmp_path / "does-not-exist.joblib")
    assert model is not None
    assert metadata["model_name"]
