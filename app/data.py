"""Deterministic synthetic housing dataset.

The dataset is generated, not collected from real listings. Prices follow a
transparent formula (area, rooms, age, distance to the city centre, garage)
plus Gaussian noise, so the project is fully reproducible offline and makes
no claim about the real Lahore property market. See the README limitations.
"""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "age_years",
    "distance_to_city_km",
    "has_garage",
]

RANDOM_STATE = 42


def generate_dataset(n_samples: int = 2000, random_state: int = RANDOM_STATE):
    """Return (X, y) where y is the house price in PKR."""
    rng = np.random.default_rng(random_state)

    area_sqft = rng.uniform(600, 6000, n_samples)
    bedrooms = rng.integers(1, 8, n_samples)
    bathrooms = np.clip(bedrooms + rng.integers(-1, 2, n_samples), 1, 6)
    age_years = rng.uniform(0, 40, n_samples)
    distance_km = rng.uniform(0.5, 30, n_samples)
    has_garage = rng.integers(0, 2, n_samples)

    # Price model in PKR: base land/structure value per sq ft, room premiums,
    # depreciation with age, discount with distance, garage premium.
    price = (
        area_sqft * 11_000
        + bedrooms * 900_000
        + bathrooms * 650_000
        - age_years * 140_000
        - distance_km * 320_000
        + has_garage * 1_200_000
        + 4_000_000
    )
    price = np.clip(price, 3_000_000, None)
    price = price + rng.normal(0, 1_800_000, n_samples)
    price = np.clip(price, 2_500_000, None)

    X = np.column_stack(
        [area_sqft, bedrooms, bathrooms, age_years, distance_km, has_garage]
    ).astype(float)
    return X, price
