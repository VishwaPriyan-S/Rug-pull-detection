# Hybrid GNN-Based Early Rug Pull Detection
## Stage 1: LightGBM Branch

---

## Project Status

| Stage | Component | Status |
|---|---|---|
| 1 | Blockchain Data (Etherscan V2 + Uniswap V2) | ✅ Implemented |
| 1 | Launch-Anchored Feature Extraction (21 features) | ✅ Implemented |
| 1 | Non-Rug-Pull Token Collector (`collect_legit_tokens.py`) | ✅ Implemented |
| 1 | LightGBM Training (5-Fold CV + F1 Threshold Tuning) | ✅ Implemented |
| 1 | FastAPI `/analyze` + Web UI | ✅ Implemented |
| 2 | GraphSAGE Branch | 🔜 Next stage |
| 3 | Fusion Classifier | 🔜 Future |

---

## Dataset Reality

- **Rug-pull positives (`label=1`)**: `data/rugpull_full_dataset_new.csv` contains **2,391** records (**2,303 ETH**, **88 BSC**).
- **Legitimate negatives (`label=0`)**:
  - Run `python -m training.collect_legit_tokens` to gather up to **2,500+** verified non-rug Ethereum tokens from Uniswap, CoinGecko, and 1inch token lists into `data/legitimate_tokens.csv` (automatically excluding any address in `rugpull_full_dataset_new.csv`).
  - If `data/legitimate_tokens.csv` is not present, `build_training_data.py` falls back to the 20 curated `LEGITIMATE_TOKENS`.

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
   Etherscan V2 + Uniswap V2 Logs  (or MOCK if no API key)
            |
            v
   Launch Anchor Resolution:
     1. First Uniswap V2 Mint (preferred quote: WETH/USDC/USDT/DAI)
     2. Fallback -> First ERC-20 Transfer
     3. Fallback -> Contract Deployment
            |
            v
   Feature Extraction (first 6h from launch anchor; balances from deployment)
            |
            v
   LightGBM (5-Fold CV + F1-tuned threshold)
            |
            v
   rug_pull_probability  [0.0 -> 1.0]  ->  LOW / MEDIUM / HIGH
```

---

## Setup

### 1. Install Dependencies

**Linux / macOS:**
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Etherscan API Key

Copy `.env.example` to `.env` inside `backend/`:

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Edit `backend/.env` and set `ETHERSCAN_API_KEY` (get a free key at https://etherscan.io/apis):
- If `ETHERSCAN_API_KEY` is **set** → `REAL_BLOCKCHAIN` mode.
- If `ETHERSCAN_API_KEY` is **not set** → `/analyze` runs in `MOCK` demo mode, and training requires `--allow-mock`.

---

## How to Train LightGBM

All training commands must be run from inside `backend/` with your Python virtual environment activated.

### Option A — Full Pipeline (One Command)
```bash
cd backend
python run_pipeline.py --collect-legit --max-rugpull 1000 --max-legit 1000
```
Pass `--max-rugpull 0 --max-legit 0` to process all available tokens in both CSVs.

### Option B — Step-by-Step (Recommended for Large Datasets)

1. **Collect verified legitimate ETH tokens** into `data/legitimate_tokens.csv`:
   ```bash
   python -m training.collect_legit_tokens --max-tokens 2500
   ```

2. **Build the training dataset** into `dataset/training_features.csv` (resumable with incremental checkpoints every 10 tokens):
   ```bash
   python -m training.build_training_data --max-rugpull 1000 --max-legit 1000 --save-every 10
   ```
   - Useful flags: `--no-resume` (start fresh), `--early-hours 24.0` (custom observation window), `--chain ETH`.

3. **Train LightGBM** (runs Stratified 5-Fold CV, tunes the F1 probability threshold, and writes `backend/models/lightgbm_model.pkl` + `backend/models/feature_schema.json`):
   ```bash
   python -m training.train_lightgbm
   ```
   - Add `--chronological` to evaluate on a time-ordered 80/20 split instead of a stratified split.

### Quick Smoke Test Without an API Key (Demo Only)
```bash
python run_pipeline.py --allow-mock --max-rugpull 60 --max-legit 20
```

---

## How to Run in Python

### 1. Run the FastAPI Server & Web UI

> **Important:** Do **not** run `python main.py` directly (`main.py` defines the FastAPI `app` without a `__main__` entrypoint). Always start the server using **`uvicorn`**:

```bash
cd backend
uvicorn main:app --reload
```

- **Web UI:** http://127.0.0.1:8000
- **Interactive Swagger Docs:** http://127.0.0.1:8000/docs

*(Retrain `lightgbm_model.pkl` first so it matches the 21-feature schema; otherwise `load_model()` will raise a schema mismatch.)*

### 2. Run Inference Directly in Python

You can also invoke the prediction pipeline directly from Python (run from `backend/`):

```python
from prediction.predictor import analyze_token

result = analyze_token("0xc3c51c071e5f1eca09575ac35e90956ae3b27311")
print(result["risk_level"], result["rug_pull_probability"])
```

---

## API Endpoints

### `POST /analyze`
```json
{
    "token_address": "0xc3c51c071e5f1eca09575ac35e90956ae3b27311"
}
```

### Other Endpoints
| Endpoint | Description |
|---|---|
| `GET /` | Web UI (`static/index.html`) or API info |
| `GET /api/info` | Project info + model status |
| `GET /health` | Health check & `data_mode` |
| `GET /model/status` | Model loaded, feature schema, CV & test metrics |
| `GET /dataset/stats` | Stats from the raw rug-pull CSV |
| `GET /architecture` | Full planned Stage 1/2/3 architecture |

---

## Feature Schema (21 Features)

| Feature | Description |
|---|---|
| `num_transfers` | ERC-20 transfers inside `[anchor_timestamp, cutoff]` |
| `transfers_first_hour` | Transfers in the first 1h after launch anchor |
| `early_transfer_ratio` | `transfers_first_hour / num_transfers` |
| `num_unique_holders` | Wallets with positive net balance at cutoff |
| `num_unique_senders` | Unique senders in active window |
| `holder_concentration` | Top holder share from net balances |
| `gini_coefficient` | Gini inequality of positive net balances |
| `deployer_tx_count` | Deployer normal txs inside `[anchor, cutoff]` |
| `deployer_pre_tx_count` | Deployer normal txs prior to `deployment_block` |
| `deploy_to_launch_delay_hours` | Hours from contract deployment to launch anchor |
| `is_contract_verified` | `1.0` if contract ABI is verified on Etherscan, else `0.0` |
| `mint_flag` | `1`/`0` if verified ABI has mint function (`-1` if unverified) |
| `pause_flag` | `1`/`0` if verified ABI has pause function (`-1` if unverified) |
| `blacklist_flag` | `1`/`0` if verified ABI has blacklist/antibot/freeze (`-1` if unverified) |
| `tax_modify_flag` | `1`/`0` if verified ABI has tax/fee setter (`-1` if unverified) |
| `dex_pair_found` | `1.0` pair found, `0.0` none in window, `-1.0` pre-Uniswap V2 |
| `lp_mint_count` | Uniswap V2 `Mint` event count in window |
| `lp_burn_count` | Uniswap V2 `Burn` event count in window |
| `net_liquidity_retained_ratio` | `max(0.0, 1.0 - liquidity_removed_ratio)` |
| `liquidity_removed_ratio` | `removed_raw / added_raw` |
| `liquidity_removal_velocity` | `liquidity_removed_ratio * 100 / early_hours` |

Missing/unavailable features use `-1.0` sentinel → replaced with `NaN` → LightGBM handles natively.

---

## Project Structure

```
rugpull_detection_backend/
├── README.md
├── CHANGES_LOG.txt
├── data/
│   ├── rugpull_full_dataset_new.csv   <- 2,391 known rug-pull addresses
│   └── legitimate_tokens.csv          <- (created by collect_legit_tokens.py)
├── dataset/
│   └── training_features.csv          <- (created by build_training_data.py)
└── backend/
    ├── main.py                        <- FastAPI app (run via uvicorn main:app)
    ├── config.py                      <- Central configuration
    ├── run_pipeline.py                <- One-shot: collect + build + train + test
    ├── requirements.txt
    ├── .env.example
    ├── data/
    │   ├── etherscan.py               <- Etherscan V2 API wrapper
    │   ├── dex_features.py            <- Uniswap V2 pair/Mint/Burn collector
    │   ├── token_collector.py         <- Shared launch-anchored observation pipeline
    │   └── mock_data.py               <- Synthetic data (DEMO ONLY)
    ├── features/
    │   ├── feature_extractor.py       <- 21-feature extraction & balance reconstruction
    │   └── lp_lock_features.py        <- LP lock percentage helper
    ├── training/
    │   ├── collect_legit_tokens.py    <- Collects non-rug-pull ETH tokens
    │   ├── build_training_data.py     <- Resumable dataset builder
    │   └── train_lightgbm.py          <- 5-Fold CV + F1 threshold tuning + save model
    ├── prediction/
    │   └── predictor.py               <- Inference pipeline
    ├── models/
    │   ├── lightgbm_model.pkl
    │   └── feature_schema.json
    ├── static/                        <- Frontend UI
    └── tests/
        └── test_launch_anchor_and_features.py
```

---

## Running Unit Tests

```bash
python -m unittest discover -s backend/tests -v
```
