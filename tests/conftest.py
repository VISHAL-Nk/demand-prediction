"""Shared fixtures: synthetic orders, a small trained model, fake products. No MongoDB needed."""
import os

# Settings are read at import time, so set them before anything imports core.config.
os.environ.update({
    "DEMAND_JWT_SECRET": "test-secret-for-unit-tests-only-32b",
    "DEMAND_SERVICE_KEY": "test-service-key",
    "DEMAND_FORECAST_ANCHOR": "data",
})
os.environ.pop("MONGODB_URI", None)

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from core.data import DemandCache, to_daily_demand
from core.features import FEATURES, build_features
from core.forecast import ForecastService
from core.model import DemandModel
from core.products import Product
from core.runtime import set_service

SELLER_A = "64a000000000000000000001"
SELLER_B = "64b000000000000000000002"
P_MUG = "6921b30e08f9798abdeb71c2"      # seller A, popular, low stock
P_LAMP = "6921b30e08f9798abdeb71c3"     # seller A, slow
P_DESK = "6921b30e08f9798abdeb71c4"     # seller B
P_NEW = "6921b30e08f9798abdeb71c5"      # seller A, never ordered


def synthetic_orders(days=240, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-09-01", periods=days, freq="D")
    rows = []
    for pid, base in [(P_MUG, 6.0), (P_LAMP, 0.6), (P_DESK, 2.5)]:
        for d in dates:
            weekly = 1.5 if d.day_of_week >= 5 else 1.0
            q = rng.poisson(base * weekly)
            if q:
                rows.append({"date": d, "product_id": pid, "quantity": int(q)})
    return pd.DataFrame(rows)


class FakeProducts:
    def __init__(self):
        self.items = {
            P_MUG: Product(P_MUG, "Ceramic Coffee Mug Set", stock=10, price=499, seller_id=SELLER_A),
            P_LAMP: Product(P_LAMP, "Desk Lamp", stock=40, price=1299, seller_id=SELLER_A),
            P_DESK: Product(P_DESK, "Standing Desk", stock=1, price=15999, seller_id=SELLER_B),
            P_NEW: Product(P_NEW, "New Teapot", stock=5, price=899, seller_id=SELLER_A),
        }

    def get(self, product_id):
        return self.items.get(product_id)

    def list(self, seller_id=None):
        return [p for p in self.items.values() if seller_id is None or p.seller_id == seller_id]


@pytest.fixture(scope="session")
def daily_demand():
    return to_daily_demand(synthetic_orders())


@pytest.fixture(scope="session")
def trained_model(daily_demand):
    feats = build_features(daily_demand)
    m = xgb.XGBRegressor(n_estimators=40, max_depth=4, learning_rate=0.1, random_state=42)
    m.fit(feats[FEATURES], feats["target"])
    return m


@pytest.fixture()
def service(daily_demand, trained_model):
    model = DemandModel()
    model.use(trained_model, {"trained_at": "2026-01-01T00:00:00+00:00"})
    svc = ForecastService(DemandCache(loader=lambda: daily_demand, ttl=3600), model, FakeProducts(),
                          anchor="data")
    set_service(svc)
    yield svc
    set_service(None)
