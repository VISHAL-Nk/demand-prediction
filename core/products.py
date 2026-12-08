"""Product lookups (name, stock, price, owner) from the shared Deligo MongoDB."""
from dataclasses import dataclass
from typing import Protocol

from bson import ObjectId
from bson.errors import InvalidId

from .db import get_db


@dataclass(frozen=True)
class Product:
    id: str
    name: str
    stock: float
    price: float
    seller_id: str | None
    order_count: int = 0


class ProductStore(Protocol):
    def get(self, product_id: str) -> Product | None: ...
    def list(self, seller_id: str | None = None) -> list[Product]: ...


def _oid(value: str) -> ObjectId | None:
    try:
        return ObjectId(value)
    except (InvalidId, TypeError):
        return None


def _to_product(doc: dict) -> Product:
    seller = doc.get("sellerId")
    return Product(
        id=str(doc["_id"]),
        name=doc.get("name", "Unknown"),
        stock=doc.get("stock", 0) or 0,
        price=doc.get("price", 0) or 0,
        seller_id=str(seller) if seller is not None else None,
        order_count=doc.get("orderCount", 0) or 0,
    )


class MongoProductStore:
    _fields = {"name": 1, "stock": 1, "price": 1, "sellerId": 1, "orderCount": 1}

    def get(self, product_id: str) -> Product | None:
        oid = _oid(product_id)
        if oid is None:
            return None
        doc = get_db().products.find_one({"_id": oid}, self._fields)
        return _to_product(doc) if doc else None

    def list(self, seller_id: str | None = None) -> list[Product]:
        query = {}
        if seller_id:
            oid = _oid(seller_id)
            if oid is None:
                return []
            query["sellerId"] = oid
        return [_to_product(d) for d in get_db().products.find(query, self._fields)]
