import numpy as np
import pandas as pd
import pytest

from core.features import FEATURES, build_features, next_day_features
from core.forecast import NoHistory
from tests.conftest import P_DESK, P_LAMP, P_MUG, P_NEW, SELLER_A


def test_next_day_features_match_training_features(daily_demand):
    feats = build_features(daily_demand)
    hist = daily_demand[daily_demand.product_id == P_MUG].sort_values("date").reset_index(drop=True)
    fm = feats[feats.product_id == P_MUG].set_index("date")
    for idx in (40, 100, len(hist) - 1):
        date = hist.loc[idx, "date"]
        got = next_day_features(hist.loc[: idx - 1, "quantity"].to_numpy(float), date)
        want = fm.loc[date, FEATURES]
        for f in FEATURES:
            assert got[f] == pytest.approx(float(want[f]), abs=1e-9), f


def legacy_forecast(model, df, product_id, days):
    """The original main.py algorithm (rebuilds every feature each step)."""
    cur = df[df.product_id == product_id].copy()
    cur["quantity"] = cur["quantity"].astype(float)
    last = cur["date"].max()
    out = []
    for _ in range(days):
        t = last + pd.Timedelta(days=1)
        cur = pd.concat([cur, pd.DataFrame([{"product_id": product_id, "date": t, "quantity": 0.0}])],
                        ignore_index=True)
        row = build_features(cur)
        row = row[row["date"] == t].iloc[-1]
        p = max(0, model.predict(pd.DataFrame([row[FEATURES]]))[0])
        out.append(round(float(p), 2))
        cur.loc[cur["date"] == t, "quantity"] = p
        last = t
    return out


def test_fast_forecast_equals_original_algorithm(service, daily_demand, trained_model):
    new = service.forecast(P_MUG, 10)
    old = legacy_forecast(trained_model, daily_demand, P_MUG, 10)
    assert [f["predicted_demand"] for f in new["forecasts"]] == pytest.approx(old, abs=0.011)


def test_forecast_shape_and_dates(service, daily_demand):
    fc = service.forecast(P_MUG, 7)
    last = daily_demand["date"].max()
    assert fc["forecast_days"] == 7 and len(fc["forecasts"]) == 7
    assert fc["forecasts"][0]["date"] == (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    assert fc["data_last_date"] == last.strftime("%Y-%m-%d")
    assert len(fc["history"]) == 90
    assert all(f["predicted_demand"] >= 0 for f in fc["forecasts"])
    assert fc["total_predicted_demand"] == pytest.approx(sum(f["predicted_demand"] for f in fc["forecasts"]))


def test_days_are_clamped(service):
    assert service.forecast(P_MUG, 0)["forecast_days"] == 1
    assert service.forecast(P_MUG, 365)["forecast_days"] == 30


def test_no_history(service):
    with pytest.raises(NoHistory):
        service.forecast(P_NEW, 7)
    o = service.product_outlook(service.get_product(P_NEW), 7)
    assert o["has_history"] is False and o["total_predicted_demand"] == 0


def test_today_anchor_pads_zero_days(service):
    service.anchor = "today"
    fc = service.forecast(P_MUG, 3)
    assert fc["forecast_start"] == pd.Timestamp.now().normalize().strftime("%Y-%m-%d")


def test_stock_alerts_scoped_and_sorted(service):
    res = service.stock_alerts(SELLER_A, 7)
    ids = [a["product_id"] for a in res["alerts"]]
    assert P_MUG in ids and P_DESK not in ids and P_LAMP not in ids
    assert res["products_without_history"] == 1 and res["errors"] == []
    shortfalls = [a["shortfall"] for a in res["alerts"]]
    assert shortfalls == sorted(shortfalls, reverse=True)


def test_restock(service):
    r = service.suggest_restock(service.get_product(P_MUG), 14, 20)
    expected = int(np.ceil(r["total_predicted_demand"] * 1.2 - 10))
    assert r["recommended_reorder_units"] == max(0, expected)
