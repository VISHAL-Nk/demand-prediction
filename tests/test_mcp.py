import json

import pytest
from mcp import Client

from api.mcp_server import build_mcp
from auth import set_process_caller
from core.access import Caller
from tests.conftest import P_DESK, P_MUG, SELLER_A, SELLER_B

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def as_seller_a(service):
    set_process_caller(Caller(role="seller", seller_id=SELLER_A))
    yield
    set_process_caller(None)


def payload(result):
    assert not result.is_error, result.content
    if result.structured_content is not None:
        sc = result.structured_content
        return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


async def test_lists_tools_resources_prompts(as_seller_a):
    async with Client(build_mcp(require_auth=False)) as c:
        tools = {t.name for t in (await c.list_tools()).tools}
        assert tools == {"forecast_product_demand", "get_stock_alerts", "top_demand_products",
                         "suggest_restock", "compare_demand"}
        prompts = {p.name for p in (await c.list_prompts()).prompts}
        assert "weekly_inventory_review" in prompts
        resources = {str(r.uri) for r in (await c.list_resources()).resources}
        assert "demand://model/info" in resources


async def test_forecast_tool(as_seller_a):
    async with Client(build_mcp(require_auth=False)) as c:
        out = payload(await c.call_tool("forecast_product_demand", {"product_id": P_MUG, "days": 7}))
        assert out["name"] == "Ceramic Coffee Mug Set"
        assert len(out["daily_forecast"]) == 7
        assert out["projected_stockout_date"] is not None  # stock 10, ~6/day


async def test_seller_cannot_read_other_sellers_product(as_seller_a):
    async with Client(build_mcp(require_auth=False)) as c:
        res = await c.call_tool("forecast_product_demand", {"product_id": P_DESK})
        assert res.is_error and "Access denied" in res.content[0].text


async def test_seller_cannot_widen_scope(as_seller_a):
    async with Client(build_mcp(require_auth=False)) as c:
        res = await c.call_tool("get_stock_alerts", {"seller_id": SELLER_B})
        assert res.is_error
        mine = payload(await c.call_tool("get_stock_alerts", {"days": 7}))
        assert {a["product_id"] for a in mine["alerts"]} <= {P_MUG}


async def test_restock_and_top(as_seller_a):
    async with Client(build_mcp(require_auth=False)) as c:
        r = payload(await c.call_tool("suggest_restock", {"product_id": P_MUG, "days": 14}))
        assert r["recommended_reorder_units"] > 0
        top = payload(await c.call_tool("top_demand_products", {"days": 7, "limit": 5}))
        assert top[0]["product_id"] == P_MUG


async def test_resources_and_prompt(as_seller_a):
    async with Client(build_mcp(require_auth=False)) as c:
        info = await c.read_resource("demand://model/info")
        assert "XGBoost" in info.contents[0].text
        hist = await c.read_resource(f"demand://products/{P_MUG}/history")
        assert len(json.loads(hist.contents[0].text)["history"]) == 90
        prompt = await c.get_prompt("weekly_inventory_review", {"days": "7"})
        assert "get_stock_alerts" in prompt.messages[0].content.text


async def test_no_caller_is_denied(service):
    set_process_caller(None)
    async with Client(build_mcp(require_auth=False)) as c:
        res = await c.call_tool("get_stock_alerts", {})
        assert res.is_error and "Not authenticated" in res.content[0].text
