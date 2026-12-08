"""Forecasting operations. Plain functions over the cache, model and product store,
so REST routes, MCP tools and tests all call exactly the same code."""
import logging
import math

import numpy as np
import pandas as pd

from .config import settings
from .data import DemandCache
from .features import MAX_LOOKBACK, next_day_features
from .model import DemandModel
from .products import Product, ProductStore

log = logging.getLogger(__name__)

HISTORY_DAYS_RETURNED = 90


class NoHistory(LookupError):
    pass


class ProductNotFound(LookupError):
    pass


def clamp_days(days: int) -> int:
    return max(1, min(int(days), settings.max_forecast_days))


class ForecastService:
    def __init__(self, cache: DemandCache, model: DemandModel, products: ProductStore,
                 anchor: str | None = None):
        self.cache = cache
        self.model = model
        self.products = products
        self.anchor = anchor or settings.forecast_anchor

    # ------------------------------------------------------------------ core

    def _series(self, product_id: str) -> tuple[np.ndarray, pd.Timestamp, list[dict]]:
        """Demand array to forecast from, the first forecast date, and recent history."""
        hist = self.cache.product_history(product_id)
        if hist.empty:
            raise NoHistory(f"No order history for product {product_id}.")
        values = hist["quantity"].to_numpy(dtype=float)
        last = hist["date"].iloc[-1]

        recent = hist.tail(HISTORY_DAYS_RETURNED)
        history = [{"date": d.strftime("%Y-%m-%d"), "historical_demand": int(q)}
                   for d, q in zip(recent["date"], recent["quantity"])]

        if self.anchor == "today":
            yesterday = pd.Timestamp.now().normalize() - pd.Timedelta(days=1)
            gap = (yesterday - last).days
            if gap > 0:  # no orders since the data ended -> those days sold 0
                values = np.concatenate([values, np.zeros(gap)])
                last = yesterday
        return values, last + pd.Timedelta(days=1), history

    def forecast(self, product_id: str, days: int = 7) -> dict:
        """Autoregressive N-day forecast: each predicted day feeds the next day's lags."""
        days = clamp_days(days)
        values, start, history = self._series(product_id)
        window = list(values[-MAX_LOOKBACK:])

        forecasts = []
        for i in range(days):
            date = start + pd.Timedelta(days=i)
            pred = self.model.predict_one(next_day_features(np.asarray(window), date))
            forecasts.append({"date": date.strftime("%Y-%m-%d"), "predicted_demand": round(pred, 2)})
            window = window[1:] + [pred]

        data_last = self.cache.last_date()
        return {
            "product_id": product_id,
            "forecast_days": days,
            "forecast_start": start.strftime("%Y-%m-%d"),
            "data_last_date": data_last.strftime("%Y-%m-%d") if data_last is not None else None,
            "history": history,
            "forecasts": forecasts,
            "total_predicted_demand": round(sum(f["predicted_demand"] for f in forecasts), 2),
        }

    # ------------------------------------------------------- product-aware

    def get_product(self, product_id: str) -> Product:
        product = self.products.get(product_id)
        if product is None:
            raise ProductNotFound(f"Product {product_id} not found.")
        return product

    def product_outlook(self, product: Product, days: int = 7) -> dict:
        """Forecast plus stock context, in the shape an assistant can explain."""
        try:
            fc = self.forecast(product.id, days)
            has_history = True
        except NoHistory:
            days = clamp_days(days)
            fc = {"forecast_days": days, "forecasts": [], "total_predicted_demand": 0.0,
                  "forecast_start": None, "data_last_date": None}
            has_history = False

        stockout = None
        running = 0.0
        for f in fc["forecasts"]:
            running += f["predicted_demand"]
            if running > product.stock:
                stockout = f["date"]
                break

        total = fc["total_predicted_demand"]
        return {
            "product_id": product.id,
            "name": product.name,
            "current_stock": product.stock,
            "price": product.price,
            "has_history": has_history,
            "forecast_days": fc["forecast_days"],
            "forecast_start": fc["forecast_start"],
            "data_last_date": fc["data_last_date"],
            "daily_forecast": fc["forecasts"],
            "total_predicted_demand": total,
            "shortfall": round(max(0.0, total - product.stock), 1),
            "projected_stockout_date": stockout,
        }

    def stock_alerts(self, seller_id: str | None, days: int = 7, min_shortfall: float = 0.0,
                     sample_without_seller: int | None = 5) -> dict:
        """Products whose forecast exceeds stock, worst first.

        Without a seller (admin view of the whole catalogue) only a random sample
        of `sample_without_seller` products is checked, as before, unless it is None.
        """
        days = clamp_days(days)
        products = self.products.list(seller_id)
        sampled = False
        if seller_id is None and sample_without_seller and len(products) > sample_without_seller:
            import random
            products = random.sample(products, sample_without_seller)
            sampled = True

        alerts, no_history, errors = [], 0, []
        for p in products:
            try:
                total = self.forecast(p.id, days)["total_predicted_demand"]
            except NoHistory:
                no_history += 1
                continue
            except Exception as exc:  # keep going, but report it instead of hiding it
                log.exception("Forecast failed for %s", p.id)
                errors.append({"product_id": p.id, "error": str(exc)})
                continue
            shortfall = total - p.stock
            if shortfall > min_shortfall:
                alerts.append({
                    "product_id": p.id,
                    "name": p.name,
                    "current_stock": p.stock,
                    "predicted_demand": round(total, 1),
                    "predicted_demand_7d": round(total, 1),  # legacy key used by the dashboard
                    "shortfall": round(shortfall, 1),
                })
        alerts.sort(key=lambda a: a["shortfall"], reverse=True)
        return {
            "alerts": alerts,
            "days": days,
            "products_checked": len(products),
            "sampled": sampled,
            "products_without_history": no_history,
            "errors": errors,
        }

    def top_demand(self, seller_id: str | None, days: int = 7, limit: int = 10) -> list[dict]:
        rows = []
        for p in self.products.list(seller_id):
            try:
                total = self.forecast(p.id, days)["total_predicted_demand"]
            except NoHistory:
                continue
            rows.append({"product_id": p.id, "name": p.name, "current_stock": p.stock,
                         "total_predicted_demand": total})
        rows.sort(key=lambda r: r["total_predicted_demand"], reverse=True)
        return rows[: max(1, min(limit, 50))]

    def suggest_restock(self, product: Product, days: int = 14, safety_pct: float = 20.0) -> dict:
        outlook = self.product_outlook(product, days)
        safety = max(0.0, safety_pct) / 100.0
        target = outlook["total_predicted_demand"] * (1 + safety)
        reorder = max(0, math.ceil(target - product.stock))
        return {
            "product_id": product.id,
            "name": product.name,
            "current_stock": product.stock,
            "forecast_days": outlook["forecast_days"],
            "total_predicted_demand": outlook["total_predicted_demand"],
            "safety_stock_pct": safety_pct,
            "target_stock": round(target, 1),
            "recommended_reorder_units": reorder,
            "projected_stockout_date": outlook["projected_stockout_date"],
            "has_history": outlook["has_history"],
        }
