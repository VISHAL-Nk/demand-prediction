"""MCP server: demand forecasting as tools, resources and prompts for LLM agents.

Served over Streamable HTTP at `/mcp` by main.py, or over stdio with
`python -m api.mcp_server` (for desktop MCP clients / MCP Inspector on your own machine).
Every call is scoped to the caller from auth.current_caller(): a seller only ever
sees their own products.
"""
import functools
import logging

from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.types import ToolAnnotations

from auth import DeligoTokenVerifier, current_caller
from core.access import AccessDenied
from core.config import settings
from core.forecast import ProductNotFound
from core.model import ModelNotLoaded
from core.runtime import get_service

log = logging.getLogger(__name__)

INSTRUCTIONS = """\
Deligo demand forecasting for the signed-in seller (admins see every seller).
Quantities are units sold per day, predicted by an XGBoost model trained on past orders.
Use get_stock_alerts for "will I run out?", top_demand_products for "what will sell most?",
forecast_product_demand for one product's outlook, and suggest_restock for how much to reorder.
Forecasts start the day after `data_last_date`; if that is far in the past, say the data is stale.
Never show product ids to the user when a product name is available."""

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def _friendly_errors(fn, error_cls=ToolError):
    """Turn expected failures into clear messages the model can relay to the user."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except AccessDenied as exc:
            raise error_cls(f"Access denied: {exc}") from exc
        except ProductNotFound as exc:
            raise error_cls(str(exc)) from exc
        except ModelNotLoaded as exc:
            raise error_cls("The demand model is not trained yet. Ask an admin to run train.py.") from exc
    return wrapper


def _friendly_errors_resource(fn):
    return _friendly_errors(fn, ResourceError)


def _owned_product(product_id: str):
    caller = current_caller()
    svc = get_service()
    product = svc.get_product(product_id)
    caller.check_product(product)
    return svc, product


def build_mcp(*, require_auth: bool) -> MCPServer:
    kwargs = {}
    if require_auth:
        mcp_url = settings.public_url.rstrip("/") + "/mcp"
        kwargs = {
            "token_verifier": DeligoTokenVerifier(),
            "auth": AuthSettings(issuer_url=settings.issuer_url, resource_server_url=mcp_url,
                                 required_scopes=None,
                                 # DeligoTokenVerifier already checks the JWT `aud`.
                                 validate_token_resource=False),
        }
    mcp = MCPServer(name="deligo-demand", title="Deligo demand forecasting",
                    instructions=INSTRUCTIONS, version="1.0.0", **kwargs)

    # ---------------------------------------------------------------- tools

    @mcp.tool(annotations=READ_ONLY)
    @_friendly_errors
    def forecast_product_demand(product_id: str, days: int = 7) -> dict:
        """Forecast daily units sold for one product over the next `days` (1-30).

        Returns the product's name, current stock, the daily forecast, the total,
        any shortfall versus stock and the projected stock-out date (null if none)."""
        svc, product = _owned_product(product_id)
        return svc.product_outlook(product, days)

    @mcp.tool(annotations=READ_ONLY)
    @_friendly_errors
    def get_stock_alerts(days: int = 7, min_shortfall: float = 0.0, seller_id: str | None = None) -> dict:
        """List products whose predicted demand over `days` (1-30) exceeds current stock,
        biggest shortfall first. `seller_id` is only honoured for admins."""
        caller = current_caller()
        scope = caller.scope_seller(seller_id)
        return get_service().stock_alerts(scope, days, min_shortfall,
                                          sample_without_seller=None if caller.is_admin else 5)

    @mcp.tool(annotations=READ_ONLY)
    @_friendly_errors
    def top_demand_products(days: int = 7, limit: int = 10, seller_id: str | None = None) -> list[dict]:
        """Rank the seller's products by total predicted demand over `days` (1-30). `limit` max 50."""
        scope = current_caller().scope_seller(seller_id)
        return get_service().top_demand(scope, days, limit)

    @mcp.tool(annotations=READ_ONLY)
    @_friendly_errors
    def suggest_restock(product_id: str, days: int = 14, safety_stock_pct: float = 20.0) -> dict:
        """How many units to reorder so stock covers `days` of forecast demand plus a safety
        margin (`safety_stock_pct`, default 20%)."""
        svc, product = _owned_product(product_id)
        return svc.suggest_restock(product, days, safety_stock_pct)

    @mcp.tool(annotations=READ_ONLY)
    @_friendly_errors
    def compare_demand(product_ids: list[str], days: int = 7) -> list[dict]:
        """Compare predicted demand for up to 10 products side by side."""
        rows = []
        for pid in product_ids[:10]:
            svc, product = _owned_product(pid)
            o = svc.product_outlook(product, days)
            rows.append({k: o[k] for k in ("product_id", "name", "current_stock",
                                           "total_predicted_demand", "shortfall",
                                           "projected_stockout_date", "has_history")})
        return sorted(rows, key=lambda r: r["total_predicted_demand"], reverse=True)

    # ------------------------------------------------------------ resources

    @mcp.resource("demand://model/info", name="model_info", mime_type="application/json",
                  description="Model type, features, training date, accuracy and data range.")
    def model_info() -> dict:
        current_caller()  # any authenticated caller
        svc = get_service()
        last = svc.cache.last_date()
        return {**svc.model.info(), "forecast_anchor": svc.anchor,
                "data_last_date": last.strftime("%Y-%m-%d") if last is not None else None}

    @mcp.resource("demand://products/{product_id}/history", name="product_history",
                  mime_type="application/json",
                  description="Last 90 days of actual daily demand for one product.")
    @_friendly_errors_resource
    def product_history(product_id: str) -> dict:
        svc, product = _owned_product(product_id)
        hist = svc.cache.product_history(product.id).tail(90)
        return {"product_id": product.id, "name": product.name,
                "history": [{"date": d.strftime("%Y-%m-%d"), "units": int(q)}
                            for d, q in zip(hist["date"], hist["quantity"])]}

    # -------------------------------------------------------------- prompts

    @mcp.prompt(title="Weekly inventory review")
    def weekly_inventory_review(days: int = 7) -> str:
        """Check every product for stock-out risk and propose reorders."""
        return (
            f"Review my inventory for the next {days} days.\n"
            f"1. Call get_stock_alerts(days={days}).\n"
            "2. For each alert, call suggest_restock for that product.\n"
            "3. Reply with a short table: product, current stock, forecast, units to reorder, "
            "stock-out date. Then one sentence on the most urgent item.\n"
            "If there are no alerts, say so and list the top 3 from top_demand_products."
        )

    return mcp


def main() -> None:
    """stdio entry point: trusted local use, so the caller comes from flags, not a token."""
    import argparse

    from auth import set_process_caller
    from core.access import Caller

    ap = argparse.ArgumentParser(description="Run the Deligo demand MCP server over stdio.")
    ap.add_argument("--seller-id", help="Act as this seller (SellerProfile _id). Default: admin.")
    a = ap.parse_args()
    set_process_caller(Caller(role="seller", seller_id=a.seller_id) if a.seller_id else Caller(role="admin"))

    svc = get_service()
    svc.model.load()
    build_mcp(require_auth=False).run("stdio")


if __name__ == "__main__":
    main()
