from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_ready():
    # Will be ready because lifespan isn't triggered exactly the same way in TestClient
    # But actually TestClient does run lifespan in modern fastapi versions
    with TestClient(app) as client:
        response = client.get("/ready")
        assert response.status_code == 200

def test_countries_endpoint():
    with TestClient(app) as client:
        response = client.get("/v1/countries")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        if len(data) > 0:
            assert "country_iso3" in data[0]

def test_country_risk_timeline():
    with TestClient(app) as client:
        # Test valid country
        response = client.get("/v1/countries/UKR/risk")
        assert response.status_code == 200
        assert response.json()["country_iso3"] == "UKR"

        # Test invalid country
        response = client.get("/v1/countries/ZZZ/risk")
        assert response.status_code == 404

def test_predict_endpoint():
    with TestClient(app) as client:
        payload = {
            "features": {
                "event_count": 10,
                "conflict_event_count": 2
            }
        }
        response = client.post("/v1/predict", json=payload)
        assert response.status_code == 200
        assert "risk_score" in response.json()
