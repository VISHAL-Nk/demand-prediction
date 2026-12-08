"""REST API used by Deligo's /api/seller/demand route. Response shapes are unchanged
(a few fields were added), so the seller analytics page keeps working."""
from fastapi import APIRouter, Depends, HTTPException

from auth import require_service_key
from core.forecast import NoHistory
from core.model import ModelNotLoaded
from core.runtime import get_service

router = APIRouter(prefix="/api", dependencies=[Depends(require_service_key)])


def _require_model():
    if not get_service().model.loaded:
        raise HTTPException(status_code=503, detail="Model not trained/loaded.")


@router.get("/forecast/{product_id}")
def get_forecast(product_id: str, days: int = 7):
    _require_model()
    try:
        return get_service().forecast(product_id, days)
    except NoHistory:
        raise HTTPException(status_code=404, detail="No historical data found for product.")
    except ModelNotLoaded:
        raise HTTPException(status_code=503, detail="Model not trained/loaded.")


@router.get("/stock-alerts")
def get_stock_alerts(days: int = 7, seller_id: str | None = None):
    """Products whose predicted demand over `days` exceeds current stock.
    Without seller_id, 5 random products are sampled (as before)."""
    _require_model()
    return get_service().stock_alerts(seller_id, days)


@router.get("/model-info")
def model_info():
    svc = get_service()
    first, last = svc.cache.first_date(), svc.cache.last_date()
    return {
        **svc.model.info(),
        "data_first_date": first.strftime("%Y-%m-%d") if first is not None else None,
        "data_last_date": last.strftime("%Y-%m-%d") if last is not None else None,
        "cache_loaded_at": svc.cache.loaded_at.isoformat() if svc.cache.loaded_at else None,
        "forecast_anchor": svc.anchor,
    }
