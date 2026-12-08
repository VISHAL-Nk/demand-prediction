"""Deligo Demand Prediction service.

One FastAPI process, two front doors over the same forecasting core:
  /api/*  REST for the Deligo Next.js app (X-Service-Key)
  /mcp    MCP (Streamable HTTP) for LLM agents such as the Deligo chatbot (Bearer JWT)
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.mcp_server import build_mcp
from api.rest import router
from auth import set_process_caller
from core.access import ADMIN
from core.config import settings
from core.runtime import get_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("demand")


def mcp_mode() -> str:
    if settings.jwt_secret:
        return "token"
    if settings.allow_insecure_mcp:
        return "insecure-dev"
    return "disabled"


def create_app(*, warm_cache: bool = True) -> FastAPI:
    mode = mcp_mode()
    mcp = build_mcp(require_auth=(mode == "token")) if mode != "disabled" else None
    if mode == "insecure-dev":
        log.warning("MCP running WITHOUT auth (DEMAND_ALLOW_INSECURE_MCP=1): every caller is admin.")
        set_process_caller(ADMIN)
    elif mode == "disabled":
        log.warning("MCP disabled: set DEMAND_JWT_SECRET to enable /mcp.")
    if settings.service_key is None:
        log.warning("DEMAND_SERVICE_KEY not set: REST /api/* accepts any caller that can reach %s.",
                    settings.host)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = get_service()
        if not svc.model.loaded:
            svc.model.load()
        if warm_cache:
            try:
                svc.cache.get()
            except Exception:
                log.exception("Could not warm the demand cache (MongoDB unreachable?)")
        if mcp is not None:
            async with mcp.session_manager.run():
                yield
        else:
            yield

    app = FastAPI(title="Deligo Demand Prediction API", version="2.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-Service-Key", "Mcp-Session-Id",
                       "Mcp-Protocol-Version"],
        expose_headers=["Mcp-Session-Id"],
    )

    @app.get("/health")
    def health():
        svc = get_service()
        return {"status": "ok", "model_loaded": svc.model.loaded, "mcp": mode}

    app.include_router(router)

    if mcp is not None:
        # Mounted last so /api/*, /health and /docs win; the MCP app serves /mcp
        # (and, with auth on, /.well-known/oauth-protected-resource).
        app.mount("/", mcp.streamable_http_app(streamable_http_path="/mcp", stateless_http=True,
                                               json_response=True, host=settings.host))
    else:
        @app.api_route("/mcp", methods=["GET", "POST", "DELETE"])
        def mcp_disabled():
            return JSONResponse({"error": "MCP is disabled. Set DEMAND_JWT_SECRET."}, status_code=503)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    import os
    uvicorn.run("main:app", host=settings.host, port=settings.port,
                reload=os.getenv("DEMAND_RELOAD", "0") == "1")
