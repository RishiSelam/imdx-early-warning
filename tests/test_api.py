
import pytest
import numpy as np
import httpx

from api import main


@pytest.fixture
def client():
    transport = httpx.ASGITransport(app=main.app)

    async def make_client():
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            yield client

    return make_client


@pytest.mark.asyncio
async def test_health_endpoint(client):
    async for c in client():
        response = await c.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


@pytest.mark.asyncio
async def test_root_endpoint(client):
    async for c in client():
        response = await c.get("/")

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


@pytest.mark.asyncio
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

    async for c in client():
        response = await c.post("/predict", json=payload)

    assert response.status_code == 200
    result = response.json()

    assert result["failure_probability"] == 0.8
    assert result["decision"] == "failure"
    assert "expected_costs" in result


@pytest.mark.asyncio
async def test_extra_features_are_rejected(client):
    async for c in client():
        response = await c.post(
            "/predict",
            json={"unexpected_feature": 123},
        )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_negative_file_size_is_rejected(client):
    async for c in client():
        response = await c.post(
            "/predict",
            json={"size_mb": -10},
        )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_invalid_hour_is_rejected(client):
    async for c in client():
        response = await c.post(
            "/predict",
            json={"hour_of_day": 25},
        )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_invalid_day_is_rejected(client):
    async for c in client():
        response = await c.post(
            "/predict",
            json={"day_of_week": 7},
        )

    assert response.status_code == 422
