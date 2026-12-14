"""Model training, persistence, and inference.

A scikit-learn ``HistGradientBoostingRegressor`` is trained on the synthetic
dataset from :mod:`app.data`, evaluated on a held-out split, and persisted
with joblib alongside a JSON metadata file (metrics, feature names, version).
The API loads the artifact if present and otherwise trains one in memory so a
fresh clone works without a committed binary.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from app.data import FEATURE_NAMES, RANDOM_STATE, generate_dataset

MODEL_VERSION = "1.0.0"
MODEL_NAME = "lahore-house-price-hgb"
DEFAULT_MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", Path(__file__).resolve().parent.parent / "models" / "house_price_model.joblib")
)


def metadata_path(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    return model_path.with_suffix(".json")


def train_model(n_samples: int = 2000):
    """Train and evaluate the model. Returns (model, metadata dict)."""
    X, y = generate_dataset(n_samples=n_samples)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.06,
        max_depth=None,
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metadata = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "algorithm": "HistGradientBoostingRegressor (scikit-learn)",
        "target": "house_price_pkr",
        "features": FEATURE_NAMES,
        "dataset": "Synthetic, generated deterministically in app/data.py (not real listings)",
        "n_samples": int(n_samples),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "metrics": {
            "r2": round(float(r2_score(y_test, predictions)), 4),
            "mae_pkr": round(float(mean_absolute_error(y_test, predictions)), 2),
        },
        "random_state": RANDOM_STATE,
    }
    return model, metadata


def save_model(model, metadata: dict, model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metadata_path(model_path).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path


def load_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Load (model, metadata) from disk, training in memory if no artifact."""
    model_path = Path(model_path)
    meta_file = metadata_path(model_path)
    if model_path.exists() and meta_file.exists():
        return joblib.load(model_path), json.loads(meta_file.read_text(encoding="utf-8"))
    return train_model()


def predict_price(model, features: list[float]) -> float:
    """Predict a single price in PKR, floored at a sane minimum."""
    X = np.array([features], dtype=float)
    return float(max(model.predict(X)[0], 0.0))
