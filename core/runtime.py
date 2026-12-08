"""The process-wide ForecastService used by REST and MCP. Tests swap it with `set_service`."""
from .data import DemandCache
from .forecast import ForecastService
from .model import DemandModel
from .products import MongoProductStore

_service: ForecastService | None = None


def build_default() -> ForecastService:
    return ForecastService(DemandCache(), DemandModel(), MongoProductStore())


def get_service() -> ForecastService:
    global _service
    if _service is None:
        _service = build_default()
    return _service


def set_service(service: ForecastService | None) -> None:
    global _service
    _service = service
