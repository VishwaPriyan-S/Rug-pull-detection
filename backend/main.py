"""
main.py
-------
FastAPI application — Stage 1: LightGBM branch only.

Architecture:
  USER → token_address → FastAPI → Etherscan/Mock data
       → Feature Extraction → LightGBM → Risk Probability
       → LOW / MEDIUM / HIGH

Note on GraphSAGE:
  The graph branch is NOT implemented in Stage 1.
  This file is structured so the graph branch can be
  plugged in alongside the LightGBM branch in Stage 2.

Endpoints:
  GET  /              — health / project info
  GET  /health        — health check
  GET  /model/status  — model loaded, schema, training metrics
  POST /analyze       — main prediction endpoint
  GET  /dataset/stats — stats from the raw rug-pull CSV
"""

import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Allow running from backend/ directory
# ---------------------------------------------------------------------------

_BACKEND_DIR = Path(__file__).resolve().parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pandas as pd

from data import etherscan as eth_api
from features.feature_extractor import FEATURE_COLUMNS
from prediction.predictor import RugPullPredictor, get_predictor

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Rug Pull Detection API — Stage 1 (LightGBM)",
    description=(
        "Early rug-pull detection using token-level tabular features + LightGBM.\n\n"
        "Stage 1: LightGBM branch only.\n"
        "Stage 2 (future): GraphSAGE + Fusion Classifier.\n\n"
        "Data mode: REAL_BLOCKCHAIN if ETHERSCAN_API_KEY is set, else MOCK."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths
BASE_DIR    = _BACKEND_DIR.parent
DATASET_CSV = BASE_DIR / "data" / "rugpull_full_dataset_new.csv"
STATIC_DIR  = _BACKEND_DIR / "static"

# Mount frontend assets
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Pre-load predictor at startup (raises error if model not trained yet)
_predictor: RugPullPredictor | None = None


@app.on_event("startup")
async def startup_event():
    global _predictor
    try:
        _predictor = get_predictor()
        print("[startup] LightGBM model loaded successfully.")
    except (FileNotFoundError, ValueError) as exc:
        print(f"[startup] WARNING: Model not ready — {exc}")
        print("[startup] Run: python run_pipeline.py --collect-legit")
        _predictor = None


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    token_address: str = Field(..., min_length=10, description="Ethereum token contract address")

    @field_validator("token_address")
    @classmethod
    def validate_address(cls, v: str) -> str:
        v = v.strip()
        if not v.startswith("0x") or len(v) < 10:
            raise ValueError("token_address must start with 0x")
        return v


class AnalyzeResponse(BaseModel):
    token_address:        str
    rug_pull_probability: float
    risk_level:           str
    data_mode:            str
    early_hours:          float
    features:             dict
    thresholds:           dict
    model_metrics:        dict | None = None
    note:                 str | None  = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["UI"])
def root():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {
        "project":      "Hybrid GNN-Based Early Rug Pull Detection",
        "stage":        "Stage 1 — LightGBM branch",
        "data_mode":    eth_api.data_mode(),
        "model_ready":  _predictor is not None and _predictor.model_loaded,
        "future_stages": ["Stage 2: GraphSAGE branch", "Stage 3: Fusion Classifier"],
    }


@app.get("/api/info", tags=["Info"])
def api_info():
    return {
        "project":      "Hybrid GNN-Based Early Rug Pull Detection",
        "stage":        "Stage 1 — LightGBM branch",
        "data_mode":    eth_api.data_mode(),
        "model_ready":  _predictor is not None and _predictor.model_loaded,
        "future_stages": ["Stage 2: GraphSAGE branch", "Stage 3: Fusion Classifier"],
    }


@app.get("/health", tags=["Info"])
def health():
    return {
        "status":        "healthy",
        "model_ready":   _predictor is not None and _predictor.model_loaded,
        "data_mode":     eth_api.data_mode(),
        "dataset_exists": DATASET_CSV.exists(),
    }


@app.get("/model/status", tags=["Model"])
def model_status():
    """Return model load status and training metrics (if available)."""
    if _predictor is None or not _predictor.model_loaded:
        return {
            "model_loaded": False,
            "message":      "Model not trained yet. Run: python -m training.train_lightgbm",
        }
    return {
        "model_loaded":   True,
        "feature_columns": FEATURE_COLUMNS,
        "n_features":      len(FEATURE_COLUMNS),
        "schema":          _predictor._schema,
    }


@app.post("/analyze", response_model=AnalyzeResponse, tags=["Prediction"])
def analyze_token(request: AnalyzeRequest):
    """
    Main prediction endpoint.

    Given a token contract address, retrieves early on-chain data,
    extracts tabular features, and returns LightGBM rug-pull probability.

    POST body:
        { "token_address": "0x..." }

    Response:
        {
            "token_address": "0x...",
            "rug_pull_probability": 0.82,
            "risk_level": "HIGH",
            "data_mode": "REAL_BLOCKCHAIN",
            "early_hours": 6.0,
            "features": { "num_transfers": 842, ... },
            "thresholds": { "low": 0.33, "medium": 0.66 },
            "model_metrics": { "pr_auc": 0.91, ... }
        }
    """
    if _predictor is None or not _predictor.model_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "LightGBM model is not loaded. "
                "Run 'python -m training.train_lightgbm' first, then restart the API."
            ),
        )

    try:
        result = _predictor.predict(request.token_address)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")

    return AnalyzeResponse(**result)


@app.get("/dataset/stats", tags=["Dataset"])
def dataset_stats():
    """Return statistics from the raw rug-pull CSV dataset."""
    if not DATASET_CSV.exists():
        raise HTTPException(status_code=404, detail="Dataset CSV not found.")
    try:
        df = pd.read_csv(DATASET_CSV)
        df.columns = df.columns.str.strip()
        return {
            "total_rug_pull_records": int(len(df)),
            "columns":                list(df.columns),
            "chain_distribution":     df["Chain"].value_counts().to_dict()
            if "Chain" in df.columns else {},
            "type_distribution":      df["Type"].value_counts().to_dict()
            if "Type" in df.columns else {},
            "root_cause_distribution": df["Root Causes"].value_counts().to_dict()
            if "Root Causes" in df.columns else {},
            "note": (
                "This dataset contains ONLY rug-pull records (label=1). "
                "Legitimate tokens are added separately during training."
            ),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/architecture", tags=["Info"])
def architecture():
    """Describe the full planned architecture (Stage 1 is implemented)."""
    return {
        "stage_1_lightgbm": {
            "status": "IMPLEMENTED",
            "flow": ["token_address", "Etherscan API", "feature_extraction", "LightGBM", "risk_score"],
            "features": FEATURE_COLUMNS,
        },
        "stage_2_graphsage": {
            "status": "NOT YET IMPLEMENTED",
            "planned": ["wallet graph construction", "GraphSAGE encoder", "graph embedding"],
        },
        "stage_3_fusion": {
            "status": "NOT YET IMPLEMENTED",
            "planned": ["concat LightGBM + GraphSAGE outputs", "fusion classifier", "final score"],
        },
    }
