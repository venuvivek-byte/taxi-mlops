from fastapi.testclient import TestClient
from app import app

client = TestClient(app)
GOOD_RIDE = {"PULocationID": 161, "DOLocationID": 236, "trip_distance": 2.5}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_valid_ride():
    r = client.post("/predict", json=GOOD_RIDE)
    assert r.status_code == 200
    body = r.json()
    assert 1.0 <= body["duration_minutes"] <= 60.0
    assert "model_version" in body


def test_rejects_negative_distance():
    r = client.post("/predict", json={**GOOD_RIDE, "trip_distance": -5})
    assert r.status_code == 422


def test_rejects_missing_field():
    r = client.post("/predict", json={"PULocationID": 161})
    assert r.status_code == 422


def test_guardrail_on_rare_route():
    r = client.post("/predict", json={"PULocationID": 1, "DOLocationID": 1, "trip_distance": 1})
    assert 1.0 <= r.json()["duration_minutes"] <= 60.0