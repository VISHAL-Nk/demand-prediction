"""Loads the trained XGBoost model and the metadata `train.py` writes next to it."""
import json
import logging
import threading
from pathlib import Path

import pandas as pd
import xgboost as xgb

from .config import settings
from .features import FEATURES

log = logging.getLogger(__name__)


class ModelNotLoaded(RuntimeError):
    pass


class DemandModel:
    def __init__(self, model_path: Path | None = None, info_path: Path | None = None):
        self.model_path = model_path or settings.model_path
        self.info_path = info_path or settings.model_info_path
        self._model: xgb.XGBRegressor | None = None
        self._info: dict = {}
        self._lock = threading.Lock()

    def load(self) -> bool:
        with self._lock:
            if not self.model_path.exists():
                log.warning("Model not found at %s. Run `python train.py` first.", self.model_path)
                self._model = None
                return False
            model = xgb.XGBRegressor()
            model.load_model(self.model_path)
            self._model = model
            self._info = json.loads(self.info_path.read_text()) if self.info_path.exists() else {}
            log.info("XGBoost model loaded from %s", self.model_path)
            return True

    def use(self, model: xgb.XGBRegressor, info: dict | None = None) -> None:
        """Inject an already-built model (tests, notebooks)."""
        self._model, self._info = model, info or {}

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def predict_one(self, features: dict) -> float:
        if self._model is None:
            raise ModelNotLoaded("Model not trained/loaded. Run `python train.py`.")
        x = pd.DataFrame([features], columns=FEATURES)
        return max(0.0, float(self._model.predict(x)[0]))

    def info(self) -> dict:
        return {
            "loaded": self.loaded,
            "algorithm": "XGBoost regressor (one global model, per-product daily demand)",
            "features": FEATURES,
            "model_path": str(self.model_path),
            **self._info,
        }
