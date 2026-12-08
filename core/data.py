"""Order history -> daily demand per product, plus an in-memory TTL cache."""
import datetime as dt
import logging
import threading
from typing import Callable

import pandas as pd

from .config import settings
from .db import get_db

log = logging.getLogger(__name__)


def load_daily_demand(db=None) -> pd.DataFrame:
    """Read non-cancelled orders and return [product_id, date, quantity].

    Every product gets a row for every day between the first and last order
    date (0 when nothing sold), which the lag features rely on.
    """
    db = db if db is not None else get_db()
    cursor = db.orders.find({"status": {"$ne": "cancelled"}}, {"createdAt": 1, "items": 1})

    records = []
    for order in cursor:
        order_date = pd.to_datetime(order.get("createdAt")).normalize()
        for item in order.get("items", []):
            records.append({
                "date": order_date,
                "product_id": str(item.get("productId")),
                "quantity": item.get("quantity", 1),
            })

    if not records:
        log.warning("No order records found.")
        return pd.DataFrame(columns=["product_id", "date", "quantity"])

    return to_daily_demand(pd.DataFrame(records))


def to_daily_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate line items to (product, day) and reindex to a continuous date range."""
    df = df.copy()
    dates = pd.to_datetime(df["date"])
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert(None)
    df["date"] = dates.dt.normalize()
    daily = df.groupby(["product_id", "date"])["quantity"].sum()
    date_range = pd.date_range(daily.index.get_level_values("date").min(),
                               daily.index.get_level_values("date").max(), freq="D")
    products = daily.index.get_level_values("product_id").unique()
    full = pd.MultiIndex.from_product([products, date_range], names=["product_id", "date"])
    out = daily.reindex(full, fill_value=0).reset_index()
    log.info("Daily demand: %d rows, %d products, %s to %s", len(out), len(products),
             date_range.min().date(), date_range.max().date())
    return out


class DemandCache:
    """Holds the daily demand table in memory and reloads it after `ttl` seconds."""

    def __init__(self, loader: Callable[[], pd.DataFrame] = load_daily_demand,
                 ttl: int | None = None):
        self._loader = loader
        self._ttl = settings.cache_ttl_seconds if ttl is None else ttl
        self._df: pd.DataFrame | None = None
        self._by_product: dict[str, pd.DataFrame] = {}
        self._loaded_at: dt.datetime | None = None
        self._lock = threading.Lock()

    def _fresh(self) -> bool:
        return (self._df is not None and self._loaded_at is not None
                and (dt.datetime.now() - self._loaded_at).total_seconds() <= self._ttl)

    def get(self) -> pd.DataFrame:
        if self._fresh():
            return self._df
        with self._lock:
            if not self._fresh():
                df = self._loader()
                self._df = df
                # Pre-split per product so a lookup is a dict hit, not a scan of ~80k rows.
                self._by_product = {pid: g.sort_values("date").reset_index(drop=True)
                                    for pid, g in df.groupby("product_id")} if not df.empty else {}
                self._loaded_at = dt.datetime.now()
        return self._df

    def product_history(self, product_id: str) -> pd.DataFrame:
        self.get()
        return self._by_product.get(product_id, pd.DataFrame(columns=["product_id", "date", "quantity"]))

    def last_date(self) -> pd.Timestamp | None:
        df = self.get()
        return None if df.empty else df["date"].max()

    def first_date(self) -> pd.Timestamp | None:
        df = self.get()
        return None if df.empty else df["date"].min()

    @property
    def loaded_at(self) -> dt.datetime | None:
        return self._loaded_at
