"""Runtime settings, read once from the environment.

Values come from (first match wins): real environment variables, a local
`.env` next to this repo, then the main Deligo app's `../.env.local`.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
load_dotenv(ROOT.parent / ".env.local")


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _list(name: str, default: str) -> list[str]:
    return [v.strip() for v in os.getenv(name, default).split(",") if v.strip()]


@dataclass(frozen=True)
class Settings:
    mongodb_uri: str | None = field(default_factory=lambda: os.getenv("MONGODB_URI"))
    host: str = field(default_factory=lambda: os.getenv("DEMAND_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("DEMAND_PORT", "8004")))
    public_url: str = field(default_factory=lambda: os.getenv("DEMAND_PUBLIC_URL", "http://localhost:8004"))
    allowed_origins: list[str] = field(
        default_factory=lambda: _list("DEMAND_ALLOWED_ORIGINS", "http://localhost:3000")
    )

    # REST: shared secret the Next.js API routes send as `X-Service-Key`.
    service_key: str | None = field(default_factory=lambda: os.getenv("DEMAND_SERVICE_KEY") or None)

    # MCP: HS256 secret Deligo uses to sign short-lived seller tokens.
    jwt_secret: str | None = field(default_factory=lambda: os.getenv("DEMAND_JWT_SECRET") or None)
    jwt_issuer: str = field(default_factory=lambda: os.getenv("DEMAND_JWT_ISSUER", "deligo"))
    jwt_audience: str = field(default_factory=lambda: os.getenv("DEMAND_JWT_AUDIENCE", "deligo-demand"))
    issuer_url: str = field(default_factory=lambda: os.getenv("DELIGO_URL", "http://localhost:3000"))

    # Local development only: lets the MCP endpoint run without tokens (acts as admin).
    allow_insecure_mcp: bool = field(default_factory=lambda: _bool("DEMAND_ALLOW_INSECURE_MCP"))

    cache_ttl_seconds: int = field(default_factory=lambda: int(os.getenv("DEMAND_CACHE_TTL", "300")))
    # "data": forecast starts the day after the last order in the data (original behaviour).
    # "today": zero-demand days are filled up to yesterday and the forecast starts today.
    forecast_anchor: str = field(default_factory=lambda: os.getenv("DEMAND_FORECAST_ANCHOR", "data"))
    max_forecast_days: int = 30

    models_dir: Path = ROOT / "models"

    @property
    def model_path(self) -> Path:
        return self.models_dir / "xgboost_demand.json"

    @property
    def model_info_path(self) -> Path:
        return self.models_dir / "model_info.json"


settings = Settings()
