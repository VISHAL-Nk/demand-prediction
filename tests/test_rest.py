import pytest
from fastapi.testclient import TestClient

from main import create_app
from tests.conftest import P_MUG, P_NEW, SELLER_A

KEY = {"X-Service-Key": "test-service-key"}


@pytest.fixture()
def client(service):
    with TestClient(create_app(warm_cache=False)) as c:
        yield c


def test_rest_requires_service_key(client):
    assert client.get(f"/api/forecast/{P_MUG}").status_code == 401
    assert client.get(f"/api/forecast/{P_MUG}", headers={"X-Service-Key": "nope"}).status_code == 401


def test_health_is_open(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["mcp"] == "token"


def test_forecast_contract_unchanged(client):
    r = client.get(f"/api/forecast/{P_MUG}?days=7", headers=KEY)
    assert r.status_code == 200
    body = r.json()
    for key in ("product_id", "forecast_days", "history", "forecasts", "total_predicted_demand"):
        assert key in body
    assert set(body["forecasts"][0]) == {"date", "predicted_demand"}
    assert set(body["history"][0]) == {"date", "historical_demand"}


def test_forecast_404_without_history(client):
    assert client.get(f"/api/forecast/{P_NEW}", headers=KEY).status_code == 404


def test_stock_alerts_contract(client):
    r = client.get(f"/api/stock-alerts?days=7&seller_id={SELLER_A}", headers=KEY)
    assert r.status_code == 200
    alert = r.json()["alerts"][0]
    for key in ("product_id", "name", "current_stock", "predicted_demand_7d", "shortfall"):
        assert key in alert


def test_model_info(client):
    body = client.get("/api/model-info", headers=KEY).json()
    assert body["loaded"] is True and body["trained_at"].startswith("2026")


def test_503_when_model_missing(client, service):
    service.model._model = None
    assert client.get(f"/api/forecast/{P_MUG}", headers=KEY).status_code == 503
