"""
prediction/predictor.py
-----------------------
Inference module for the rug-pull LightGBM model.

Flow:
  1. Receive token address
  2. Fetch blockchain data (real Etherscan or mock fallback)
  3. Extract features using the same pipeline as training
  4. Load trained LightGBM model + feature schema
  5. Predict rug_pull_probability
  6. Convert to LOW / MEDIUM / HIGH using configurable thresholds

Thresholds are configurable via environment variables or constructor args.
  Default:  LOW  < 0.33 ≤ MEDIUM < 0.66 ≤ HIGH
"""

import json
import os
import pickle
import sys
import warnings
from pathlib import Path
from typing import Optional

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd

# Allow running from backend/ or as a module
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from data import etherscan as eth_api
from data.mock_data import generate_mock_token_data
from features.feature_extractor import (
    EARLY_HOURS_DEFAULT,
    FEATURE_COLUMNS,
    build_feature_vector,
    extract_features_from_etherscan,
    extract_features_from_mock,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

MODEL_PATH  = _BACKEND_DIR / "models" / "lightgbm_model.pkl"
SCHEMA_PATH = _BACKEND_DIR / "models" / "feature_schema.json"


# ---------------------------------------------------------------------------
# Risk classification
# ---------------------------------------------------------------------------

# Default thresholds — change these without touching any other code
DEFAULT_THRESHOLD_LOW    = float(os.environ.get("THRESHOLD_LOW",    0.33))
DEFAULT_THRESHOLD_MEDIUM = float(os.environ.get("THRESHOLD_MEDIUM", 0.66))


def probability_to_risk_level(
    probability: float,
    threshold_low:    float = DEFAULT_THRESHOLD_LOW,
    threshold_medium: float = DEFAULT_THRESHOLD_MEDIUM,
) -> str:
    """
    Convert a [0, 1] rug-pull probability to LOW / MEDIUM / HIGH.

    Thresholds:
      [0.00, threshold_low)      → LOW
      [threshold_low, threshold_medium) → MEDIUM
      [threshold_medium, 1.00]   → HIGH
    """
    if probability < threshold_low:
        return "LOW"
    if probability < threshold_medium:
        return "MEDIUM"
    return "HIGH"


# ---------------------------------------------------------------------------
# Predictor class
# ---------------------------------------------------------------------------

class RugPullPredictor:
    """
    Loads the trained LightGBM model and runs inference for a given
    token contract address.
    """

    def __init__(
        self,
        model_path:       str | Path = MODEL_PATH,
        schema_path:      str | Path = SCHEMA_PATH,
        early_hours:      float = EARLY_HOURS_DEFAULT,
        threshold_low:    float = DEFAULT_THRESHOLD_LOW,
        threshold_medium: float = DEFAULT_THRESHOLD_MEDIUM,
    ):
        self.model_path       = Path(model_path)
        self.schema_path      = Path(schema_path)
        self.early_hours      = early_hours
        self.threshold_low    = threshold_low
        self.threshold_medium = threshold_medium

        self._model  = None
        self._schema = None

    # ---- Model loading ----

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    def load_model(self):
        """Load the pickled LightGBM model and feature schema."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                "Run training/train_lightgbm.py first."
            )
        with open(self.model_path, "rb") as f:
            self._model = pickle.load(f)

        if self.schema_path.exists():
            with open(self.schema_path) as f:
                self._schema = json.load(f)

    def _ensure_loaded(self):
        if not self.model_loaded:
            self.load_model()

    # ---- Data fetching ----

    def _fetch_real_features(self, address: str) -> dict:
        """Fetch real Etherscan data and extract features."""
        transfers  = eth_api.get_token_transfers(address)
        normal_txs = eth_api.get_normal_transactions(address)
        creation   = eth_api.get_contract_creation(address)
        abi        = eth_api.get_contract_abi(address)

        deployer_address = None
        if creation:
            deployer_address = creation.get("contractCreator")
        deployer_txs = (
            eth_api.get_normal_transactions(deployer_address)
            if deployer_address else []
        )

        return extract_features_from_etherscan(
            token_address=address,
            token_transfers=transfers,
            normal_transactions=normal_txs,
            contract_creation=creation,
            deployer_transactions=deployer_txs,
            contract_abi=abi,
            early_hours=self.early_hours,
        )

    def _fetch_mock_features(self, address: str) -> dict:
        """Generate mock features when no API key is present."""
        mock = generate_mock_token_data(address, early_hours=self.early_hours)
        return extract_features_from_mock(mock)

    # ---- Main prediction ----

    def predict(self, token_address: str) -> dict:
        """
        Full prediction pipeline for one token address.

        Returns
        -------
        {
            "token_address":        str,
            "rug_pull_probability": float,   # [0.0, 1.0]
            "risk_level":           str,     # LOW / MEDIUM / HIGH
            "data_mode":            str,     # REAL_BLOCKCHAIN / MOCK
            "early_hours":          float,
            "features":             dict,    # extracted feature values
            "model_metrics":        dict | None,  # from training if schema loaded
            "note":                 str | None,
        }
        """
        self._ensure_loaded()

        token_address = token_address.strip().lower()

        # ---- Fetch features ----
        if eth_api.data_mode() == "REAL_BLOCKCHAIN":
            features = self._fetch_real_features(token_address)
        else:
            features = self._fetch_mock_features(token_address)

        data_mode = features.get("data_mode", "UNKNOWN")

        # ---- Build feature vector ----
        fv = build_feature_vector(features)

        # Replace -1 sentinel with NaN (matches training preprocessing)
        fv_clean = [np.nan if v == -1.0 else v for v in fv]

        X = pd.DataFrame([fv_clean], columns=FEATURE_COLUMNS)

        # ---- Predict ----
        prob = float(self._model.predict_proba(X)[0, 1])
        risk = probability_to_risk_level(prob, self.threshold_low, self.threshold_medium)

        # ---- Build clean feature dict for response ----
        feature_display = {
            col: (None if fv[i] == -1.0 else round(fv[i], 4))
            for i, col in enumerate(FEATURE_COLUMNS)
        }

        note = None
        if data_mode == "MOCK":
            note = (
                "[DEMO MODE] Features generated from mock data, NOT real blockchain. "
                "Results are for pipeline demonstration only."
            )

        response = {
            "token_address":        token_address,
            "rug_pull_probability": round(prob, 4),
            "risk_level":           risk,
            "data_mode":            data_mode,
            "early_hours":          self.early_hours,
            "features":             feature_display,
            "thresholds": {
                "low":    self.threshold_low,
                "medium": self.threshold_medium,
            },
        }

        if self._schema and "metrics" in self._schema:
            response["model_metrics"] = self._schema["metrics"]

        if note:
            response["note"] = note

        return response


# ---------------------------------------------------------------------------
# Convenience singleton (used by FastAPI)
# ---------------------------------------------------------------------------

_predictor: Optional[RugPullPredictor] = None


def get_predictor() -> RugPullPredictor:
    """Return a cached, loaded predictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = RugPullPredictor()
        _predictor.load_model()
    return _predictor
