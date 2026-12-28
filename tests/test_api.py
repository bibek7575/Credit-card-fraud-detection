from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_prediction_requires_model_artifact():
    # In a clean checkout, model artifacts are intentionally absent until training.
    response = client.post("/predict", json={})
    assert response.status_code in (422, 503)
