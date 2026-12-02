"""
backend/prediction/predictor.py

Inference for the early-life rug-pull detector. Uses exactly the same
deployment/cutoff/transfer/DEX collection path as training.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import warnings
from pathlib import Path
from typing import Optional

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

import numpy as np
import pandas as pd

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from data import etherscan as eth_api
from data.mock_data import generate_mock_token_data
from data.token_collector import (
    InsufficientObservationWindowError,
    collect_token_observation,
)
from features.feature_extractor import (
    EARLY_HOURS_DEFAULT,
    FEATURE_COLUMNS,
    build_feature_vector,
    extract_features_from_mock,
)

MODEL_PATH = _BACKEND_DIR / "models" / "lightgbm_model.pkl"
SCHEMA_PATH = _BACKEND_DIR / "models" / "feature_schema.json"

DEFAULT_THRESHOLD_LOW = float(os.environ.get("THRESHOLD_LOW", 0.33))
DEFAULT_THRESHOLD_MEDIUM = float(os.environ.get("THRESHOLD_MEDIUM", 0.66))


def probability_to_risk_level(
    probability: float,
    threshold_low: float = DEFAULT_THRESHOLD_LOW,
    threshold_medium: float = DEFAULT_THRESHOLD_MEDIUM,
) -> str:
    if not 0 <= probability <= 1:
        raise ValueError("probability must be between 0 and 1")
    if not 0 <= threshold_low < threshold_medium <= 1:
        raise ValueError("Risk thresholds must satisfy 0 <= low < medium <= 1")
    if probability < threshold_low:
        return "LOW"
    if probability < threshold_medium:
        return "MEDIUM"
    return "HIGH"


class RugPullPredictor:
    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        schema_path: str | Path = SCHEMA_PATH,
        early_hours: float = EARLY_HOURS_DEFAULT,
        threshold_low: float = DEFAULT_THRESHOLD_LOW,
        threshold_medium: float = DEFAULT_THRESHOLD_MEDIUM,
    ):
        self.model_path = Path(model_path)
        self.schema_path = Path(schema_path)
        self.early_hours = float(early_hours)
        self.threshold_low = float(threshold_low)
        self.threshold_medium = float(threshold_medium)
        self._model = None
        self._schema = None

        if self.early_hours <= 0:
            raise ValueError("early_hours must be greater than zero")
        if not 0 <= self.threshold_low < self.threshold_medium <= 1:
            raise ValueError("Require 0 <= threshold_low < threshold_medium <= 1")

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    def load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}. Run run_pipeline.py first."
            )
        if not self.schema_path.exists():
            raise FileNotFoundError(
                f"Feature schema not found: {self.schema_path}. Retrain the model."
            )

        with self.model_path.open("rb") as handle:
            self._model = pickle.load(handle)
        with self.schema_path.open("r", encoding="utf-8") as handle:
            self._schema = json.load(handle)

        schema_columns = self._schema.get("feature_columns")
        if schema_columns != FEATURE_COLUMNS:
            self._model = None
            raise ValueError(
                "Model feature schema does not match current feature_extractor.py. "
                "Run python run_pipeline.py to rebuild and retrain."
            )

    def _ensure_loaded(self):
        if not self.model_loaded:
            self.load_model()

    def _fetch_real_features(self, address: str) -> dict:
        return collect_token_observation(address, early_hours=self.early_hours)

    def _fetch_mock_features(self, address: str) -> dict:
        mock = generate_mock_token_data(address, early_hours=self.early_hours)
        return extract_features_from_mock(mock)

    def predict(self, token_address: str) -> dict:
        self._ensure_loaded()
        if not isinstance(token_address, str):
            raise ValueError("token_address must be a string")
        token_address = token_address.strip().lower()
        if len(token_address) != 42 or not token_address.startswith("0x"):
            raise ValueError("Invalid Ethereum contract address")

        if eth_api.data_mode() == "REAL_BLOCKCHAIN":
            features = self._fetch_real_features(token_address)
        else:
            features = self._fetch_mock_features(token_address)

        vector = build_feature_vector(features)
        clean_vector = [np.nan if value == -1.0 else value for value in vector]
        X = pd.DataFrame([clean_vector], columns=FEATURE_COLUMNS)

        probability = float(self._model.predict_proba(X)[0, 1])
        risk = probability_to_risk_level(
            probability, self.threshold_low, self.threshold_medium
        )

        display_features = {
            column: (None if vector[index] == -1.0 else round(vector[index], 6))
            for index, column in enumerate(FEATURE_COLUMNS)
        }

        note = None
        if features.get("data_mode") == "MOCK":
            note = (
                "DEMO MODE: features are generated mock values, not real blockchain data."
            )

        if features.get("holder_balance_status") not in (None, "ok", "mock"):
            note = (
                (note + " " if note else "")
                + "Holder concentration/Gini could not be reliably reconstructed: "
                + str(features.get("holder_balance_status"))
            )

        return {
            "token_address": token_address,
            "rug_pull_probability": round(probability, 4),
            "risk_level": risk,
            "data_mode": features.get("data_mode", "UNKNOWN"),
            "early_hours": self.early_hours,
            "features": display_features,
            "feature_quality": {
                "holder_balance_status": features.get("holder_balance_status"),
                "dex_pair_found": features.get("dex_pair_found"),
                "anchor_type": features.get("anchor_type"),
                "observation_hours_actual": features.get("observation_hours_actual"),
            },
            "thresholds": {
                "low": self.threshold_low,
                "medium": self.threshold_medium,
            },
            "model_metrics": self._schema.get("metrics") if self._schema else None,
            "note": note,
        }


_predictor: Optional[RugPullPredictor] = None


def get_predictor() -> RugPullPredictor:
    global _predictor
    if _predictor is None:
        _predictor = RugPullPredictor()
        _predictor.load_model()
    return _predictor
