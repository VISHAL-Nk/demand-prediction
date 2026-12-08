import time

import jwt

from auth import decode_token, mint_token
from core.config import settings


def _sign(claims):
    return jwt.encode(claims, settings.jwt_secret, algorithm="HS256")


def base(**kw):
    now = int(time.time())
    return {"iss": settings.jwt_issuer, "aud": settings.jwt_audience, "exp": now + 60, "sub": "u",
            "role": "seller", "seller_id": "s1", **kw}


def test_valid_seller_token():
    assert decode_token(mint_token(role="seller", seller_id="s1"))["seller_id"] == "s1"


def test_rejects_bad_tokens():
    assert decode_token(_sign(base(exp=int(time.time()) - 5))) is None      # expired
    assert decode_token(_sign(base(aud="other"))) is None                   # wrong audience
    assert decode_token(_sign(base(iss="evil"))) is None                    # wrong issuer
    assert decode_token(_sign(base(role="customer"))) is None               # role not allowed
    claims = base(); claims.pop("seller_id")
    assert decode_token(_sign(claims)) is None                              # seller without seller_id
    assert decode_token(jwt.encode(base(), "x" * 40, algorithm="HS256")) is None  # wrong key
