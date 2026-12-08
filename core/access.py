"""Who is asking, and what they may see. Used by both the REST and MCP layers."""
from dataclasses import dataclass

from .products import Product


class AccessDenied(PermissionError):
    pass


@dataclass(frozen=True)
class Caller:
    role: str                    # "seller" or "admin"
    seller_id: str | None = None  # SellerProfile _id for sellers
    user_id: str | None = None

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def scope_seller(self, requested: str | None = None) -> str | None:
        """Seller whose products this call covers. Sellers are always pinned to themselves."""
        if self.is_admin:
            return requested
        if not self.seller_id:
            raise AccessDenied("Seller token has no seller_id.")
        if requested and requested != self.seller_id:
            raise AccessDenied("Sellers can only view their own products.")
        return self.seller_id

    def check_product(self, product: Product) -> None:
        if not self.is_admin and product.seller_id != self.seller_id:
            raise AccessDenied("This product belongs to another seller.")


ADMIN = Caller(role="admin")
