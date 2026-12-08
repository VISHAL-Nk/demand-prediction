"""Authentication for both front doors.

REST  (`/api/*`): the Next.js API routes send `X-Service-Key: $DEMAND_SERVICE_KEY`.
                  They already check the NextAuth session and product ownership.
MCP   (`/mcp`):    callers send `Authorization: Bearer <jwt>`. Deligo mints the JWT
                  (`/api/demand/mcp-token`) for a signed-in seller or admin, signed
                  HS256 with `DEMAND_JWT_SECRET`. The seller scope comes only from
                  the token, never from a tool argument.

Run `python auth.py --seller-id <id>` to mint a dev token for the MCP Inspector.
"""
import contextvars
import hmac
import time

import jwt
from fastapi import Header, HTTPException
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken

from core.access import AccessDenied, Caller
from core.config import settings

ROLES = {"seller", "admin"}


# --------------------------------------------------------------------- REST

def require_service_key(x_service_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency. No-op when DEMAND_SERVICE_KEY is unset (local dev, bound to 127.0.0.1)."""
    expected = settings.service_key
    if expected is None:
        return
    if not x_service_key or not hmac.compare_digest(x_service_key, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid X-Service-Key.")


# ---------------------------------------------------------------------- MCP

def mint_token(*, role: str, seller_id: str | None = None, user_id: str | None = None,
               ttl_seconds: int = 900, secret: str | None = None) -> str:
    """Same claims Deligo's /api/demand/mcp-token issues. Used by tests and the dev CLI."""
    now = int(time.time())
    claims = {"iss": settings.jwt_issuer, "aud": settings.jwt_audience, "iat": now,
              "exp": now + ttl_seconds, "role": role, "sub": user_id or "dev-user"}
    if seller_id:
        claims["seller_id"] = seller_id
    return jwt.encode(claims, secret or settings.jwt_secret, algorithm="HS256")


def decode_token(token: str) -> dict | None:
    if not settings.jwt_secret:
        return None
    try:
        claims = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"],
                            audience=settings.jwt_audience, issuer=settings.jwt_issuer,
                            options={"require": ["exp", "role", "sub"]})
    except jwt.PyJWTError:
        return None
    if claims.get("role") not in ROLES:
        return None
    if claims["role"] == "seller" and not claims.get("seller_id"):
        return None
    return claims


class DeligoTokenVerifier:
    """mcp `TokenVerifier`: turns a Deligo-signed JWT into an AccessToken (or None = 401)."""

    async def verify_token(self, token: str) -> AccessToken | None:
        claims = decode_token(token)
        if claims is None:
            return None
        return AccessToken(
            token=token,
            client_id=claims.get("azp", "deligo"),
            scopes=[f"demand:{claims['role']}"],
            expires_at=claims["exp"],
            resource=settings.public_url.rstrip("/") + "/mcp",
            subject=str(claims["sub"]),
            claims=claims,
        )


def caller_from_claims(claims: dict) -> Caller:
    return Caller(role=claims["role"], seller_id=claims.get("seller_id"), user_id=str(claims.get("sub")))


# Set for trusted local transports (stdio, insecure dev mode, tests) where no token exists.
local_caller: contextvars.ContextVar[Caller | None] = contextvars.ContextVar("local_caller", default=None)
_process_local_caller: Caller | None = None


def set_process_caller(caller: Caller | None) -> None:
    global _process_local_caller
    _process_local_caller = caller


def current_caller() -> Caller:
    token = get_access_token()
    if token is not None and token.claims:
        return caller_from_claims(token.claims)
    caller = local_caller.get() or _process_local_caller
    if caller is not None:
        return caller
    raise AccessDenied("Not authenticated. Send a Deligo demand token as a Bearer token.")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Mint a dev MCP token (needs DEMAND_JWT_SECRET).")
    ap.add_argument("--seller-id")
    ap.add_argument("--admin", action="store_true")
    ap.add_argument("--ttl", type=int, default=3600)
    a = ap.parse_args()
    if not settings.jwt_secret:
        raise SystemExit("Set DEMAND_JWT_SECRET first.")
    if not a.admin and not a.seller_id:
        raise SystemExit("Pass --seller-id <SellerProfile _id> or --admin.")
    print(mint_token(role="admin" if a.admin else "seller", seller_id=a.seller_id, ttl_seconds=a.ttl))
