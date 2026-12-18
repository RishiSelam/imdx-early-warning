
import pytest
import httpx
import numpy as np

from api import main


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=main.app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        yield client


@pytest.mark.anyio
async def test_health_endpoint(client):
    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


@pytest.mark.anyio
async def test_root_endpoint(client):
    response = await client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_cost_sensitive_decision():
    decision, costs = main.make_decision(0.8)

    assert decision == "failure"
    assert costs["failure"] < costs["success"]


def test_low_probability_decision():
    decision, _ = main.make_decision(0.01)

    assert decision == "success"


def test_review_is_not_selected_under_current_costs():
    for probability in np.linspace(0, 1, 101):
        decision, _ = main.make_decision(float(probability))
        assert decision != "review"


@pytest.mark.anyio
async def test_prediction_endpoint(client, monkeypatch):
    class FakeModel:
        def predict_proba(self, data):
            assert list(data.columns) == main.FEATURES
            return np.array([[0.2, 0.8]])

    monkeypatch.setattr(main, "model", FakeModel())

    payload = {
        "size_mb": 100,
        "hour_of_day": 12,
        "day_of_week": 2,
        "concurrent_jobs": 5,
        "queue_depth": 3,
        "dest_latency_ms": 120,
        "chunk_size_mb": 10,
        "quota_warning": 0,
        "file_type": "csv",
        "protocol": "sftp",
        "source": "internal",
        "region": "us-east",
    }

    response = await client.post("/predict", json=payload)

    assert response.status_code == 200
    result = response.json()

    assert result["failure_probability"] == 0.8
    assert result["decision"] == "failure"
    assert "expected_costs" in result


@pytest.mark.anyio
async def test_extra_features_are_rejected(client):
    response = await client.post(
        "/predict",
        json={"unexpected_feature": 123},
    )

    assert response.status_code == 422
