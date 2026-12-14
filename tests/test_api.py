def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["service"] == "House Price Prediction API"


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["target"] == "house_price_pkr"
    assert "area_sqft" in body["features"]
    assert 0.0 <= body["metrics"]["r2"] <= 1.0
    assert body["metrics"]["mae_pkr"] > 0


def test_predict_returns_positive_price(client, sample_house):
    response = client.post("/predict", json=sample_house)
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_price_pkr"] > 0
    assert body["predicted_price_million_pkr"] > 0
    assert body["model_version"]
    assert body["input"]["area_sqft"] == sample_house["area_sqft"]


def test_larger_house_costs_more(client, sample_house):
    small = {**sample_house, "area_sqft": 900, "bedrooms": 2, "bathrooms": 1}
    large = {**sample_house, "area_sqft": 5400, "bedrooms": 6, "bathrooms": 5}
    small_price = client.post("/predict", json=small).json()["predicted_price_pkr"]
    large_price = client.post("/predict", json=large).json()["predicted_price_pkr"]
    assert large_price > small_price


def test_predict_rejects_invalid_area(client, sample_house):
    response = client.post("/predict", json={**sample_house, "area_sqft": -10})
    assert response.status_code == 422


def test_predict_rejects_missing_field(client, sample_house):
    payload = dict(sample_house)
    del payload["bedrooms"]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_batch(client, sample_house):
    payload = {"houses": [sample_house, {**sample_house, "area_sqft": 1200}]}
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert all(p["predicted_price_pkr"] > 0 for p in body["predictions"])


def test_predict_batch_rejects_empty(client):
    response = client.post("/predict/batch", json={"houses": []})
    assert response.status_code == 422
