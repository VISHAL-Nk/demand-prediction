"""End to end over real HTTP: uvicorn + Streamable HTTP + Bearer JWT auth."""
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from auth import mint_token
from main import create_app
from tests.conftest import P_DESK, P_MUG, SELLER_A

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def server_url(service):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(warm_cache=False), host="127.0.0.1",
                                           port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    t.join(5)


def connect(url, token):
    return Client(streamable_http_client(
        f"{url}/mcp", http_client=create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})))


def test_missing_or_bad_token_is_401(server_url):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    hdrs = {"Accept": "application/json, text/event-stream"}
    assert httpx.post(f"{server_url}/mcp", json=body, headers=hdrs).status_code == 401
    forged = mint_token(role="admin", secret="some-other-secret-that-is-long-enough")
    r = httpx.post(f"{server_url}/mcp", json=body, headers={**hdrs, "Authorization": f"Bearer {forged}"})
    assert r.status_code == 401


async def test_seller_token_scopes_tools(server_url):
    token = mint_token(role="seller", seller_id=SELLER_A, user_id="u1")
    async with connect(server_url, token) as c:
        res = await c.call_tool("forecast_product_demand", {"product_id": P_MUG, "days": 5})
        assert not res.is_error
        denied = await c.call_tool("forecast_product_demand", {"product_id": P_DESK})
        assert denied.is_error and "Access denied" in denied.content[0].text


async def test_admin_token_sees_all(server_url):
    token = mint_token(role="admin", user_id="admin1")
    async with connect(server_url, token) as c:
        res = await c.call_tool("forecast_product_demand", {"product_id": P_DESK, "days": 3})
        assert not res.is_error


def test_rest_still_served_alongside_mcp(server_url):
    r = httpx.get(f"{server_url}/api/forecast/{P_MUG}", headers={"X-Service-Key": "test-service-key"})
    assert r.status_code == 200
    assert httpx.get(f"{server_url}/health").json()["status"] == "ok"
