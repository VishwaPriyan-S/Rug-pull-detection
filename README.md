# Hybrid GNN-Based Early Rug Pull Detection
## Stage 1: LightGBM Branch

---

## Project Status

| Stage | Component | Status |
|---|---|---|
| 1 | Blockchain Data (Etherscan) | ✅ Implemented |
| 1 | Feature Extraction | ✅ Implemented |
| 1 | LightGBM Training | ✅ Implemented |
| 1 | FastAPI `/analyze` | ✅ Implemented |
| 2 | GraphSAGE Branch | 🔜 Next stage |
| 3 | Fusion Classifier | 🔜 Future |

---

## Dataset Reality

The file `data/rugpull_full_dataset_new.csv` contains:
- **2,391 rows** of known rug-pull token records
- Columns: `No.`, `Chain`, `address`, `Losses`, `Type`, `Root Causes`, `Sources`, `URL`
- **ALL rows are label=1 (rug pull)**

**The label-imbalance problem is solved** by supplementing with 20 verified
legitimate tokens (USDC, LINK, UNI, AAVE, etc.) as label=0 negatives.
These are fetched via the same Etherscan pipeline.

---

## Architecture — Stage 1

```
          USER
            |
            | token_address (0x...)
            v
         FastAPI  POST /analyze
            |
            v
     Etherscan API  (or MOCK if no key)
            |
            v
   Feature Extraction (first 6 hours of token life)
     - num_transfers
     - num_unique_holders
     - holder_concentration (Gini)
     - deployer_tx_count
     - contract_age_days
     - mint_flag / pause_flag
            |
            v
        LightGBM
            |
            v
   rug_pull_probability  [0.0 → 1.0]
            |
            v
   LOW / MEDIUM / HIGH
```

---

## Setup

### 1. Install dependencies

```powershell
cd backend
.venv\Scripts\activate       # use existing venv
pip install -r requirements.txt
```

Or create a new venv:

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Etherscan API key

Copy the template:

```powershell
copy .env.example .env
```

Edit `.env` and replace `your_etherscan_api_key_here` with your real key.

Get a free key at: https://etherscan.io/apis

If you skip this step → the system runs in **MOCK mode** (demo only).

---

## Running the Pipeline (for the Demo)

### Step 1 — Build training data + train LightGBM

```powershell
cd backend
python run_pipeline.py
```

This will:
1. Fetch features for ~60 rug-pull tokens (ETH only)
2. Fetch features for ~20 legitimate tokens
3. Train LightGBM
4. Print real Accuracy / Precision / Recall / F1 / PR-AUC metrics
5. Save `models/lightgbm_model.pkl` and `models/feature_schema.json`

### Step 2 — Start the API

```powershell
cd backend
uvicorn main:app --reload
```

API: http://127.0.0.1:8000
Swagger: http://127.0.0.1:8000/docs

---

## API Endpoints

### `POST /analyze` — Main prediction

```json
POST /analyze
{
    "token_address": "0xc3c51c071e5f1eca09575ac35e90956ae3b27311"
}
```

Response:

```json
{
    "token_address": "0xc3c51c071e5f1eca09575ac35e90956ae3b27311",
    "rug_pull_probability": 0.87,
    "risk_level": "HIGH",
    "data_mode": "REAL_BLOCKCHAIN",
    "early_hours": 6.0,
    "features": {
        "num_transfers": 842,
        "num_unique_holders": 132,
        "holder_concentration": 0.72,
        "gini_coefficient": 0.81,
        "deployer_tx_count": 3,
        "contract_age_days": 91.2,
        "avg_tx_value_eth": 0.04,
        "mint_flag": 1,
        "pause_flag": 0,
        "lp_lock_status": null,
        "liquidity_removal_velocity": null
    },
    "thresholds": { "low": 0.33, "medium": 0.66 },
    "model_metrics": { "pr_auc": 0.91, "precision": 0.88, "recall": 0.85 }
}
```

### Other endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Project info + model status |
| `GET /health` | Health check |
| `GET /model/status` | Model loaded, feature schema, training metrics |
| `GET /dataset/stats` | Stats from the raw CSV |
| `GET /architecture` | Full planned architecture |

---

## Feature Schema

| Feature | Source | Early-window? |
|---|---|---|
| `num_transfers` | Etherscan `tokentx` | ✅ Yes |
| `num_unique_holders` | Etherscan `tokentx` | ✅ Yes |
| `num_unique_senders` | Etherscan `tokentx` | ✅ Yes |
| `holder_concentration` | Computed from transfers | ✅ Yes |
| `gini_coefficient` | Computed from transfers | ✅ Yes |
| `deployer_tx_count` | Etherscan deployer wallet | ✅ Yes |
| `avg_tx_value_eth` | Etherscan `txlist` | ✅ Yes |
| `contract_age_days` | First tx timestamp | ✅ Yes |
| `mint_flag` | Contract ABI (if verified) | N/A |
| `pause_flag` | Contract ABI (if verified) | N/A |
| `lp_lock_status` | **Not yet available** (needs TheGraph) | — |
| `liquidity_removal_velocity` | **Not yet available** (needs DEX data) | — |

Missing features are set to `-1` sentinel → replaced with `NaN` → LightGBM handles natively.

---

## Project Structure

```
rugpull_detection_backend/
│
├── backend/
│   ├── main.py                      ← FastAPI app
│   ├── config.py                    ← Central configuration
│   ├── run_pipeline.py              ← One-shot: build data + train + test
│   ├── requirements.txt
│   ├── .env.example                 ← Copy to .env and add API key
│   │
│   ├── data/
│   │   ├── etherscan.py             ← Etherscan API wrapper
│   │   └── mock_data.py             ← Mock data (DEMO ONLY)
│   │
│   ├── features/
│   │   └── feature_extractor.py    ← Feature extraction + early-detection window
│   │
│   ├── training/
│   │   ├── build_training_data.py  ← Build labelled training CSV
│   │   └── train_lightgbm.py       ← Train + evaluate + save model
│   │
│   ├── prediction/
│   │   └── predictor.py            ← Inference pipeline
│   │
│   └── models/
│       ├── lightgbm_model.pkl      ← (created after training)
│       └── feature_schema.json     ← (created after training)
│
├── data/
│   └── rugpull_full_dataset_new.csv  ← 2,391 known rug-pull addresses
│
└── dataset/
    └── training_features.csv       ← (created by build_training_data.py)
```

---

## Data Mode

The system clearly distinguishes real from synthetic data:

| Condition | `data_mode` field | Note |
|---|---|---|
| `ETHERSCAN_API_KEY` is set | `REAL_BLOCKCHAIN` | Real on-chain data |
| No API key | `MOCK` | Synthetic demo data |

All API responses include the `data_mode` field. When in MOCK mode, a warning `note` is included in the response.

---

## Stage 2 — Future (GraphSAGE)

The architecture is designed to be extended:
- `prediction/predictor.py` returns the LightGBM probability
- A GraphSAGE module will return a graph embedding
- A fusion classifier will combine both
- `main.py` has placeholder `/architecture` endpoint describing Stage 2/3
