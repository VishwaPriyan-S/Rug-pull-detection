"""
training/build_training_data.py
--------------------------------
Builds the training DataFrame for the LightGBM model.

LABEL STRATEGY:
  label = 1  →  rug-pull tokens  (from rugpull_full_dataset_new.csv)
  label = 0  →  known-legitimate tokens  (hardcoded verified addresses below)

The CSV contains ONLY rug-pull examples. We cannot train a binary classifier
with only one class. Known-legitimate tokens are manually selected major ETH
tokens with long verified histories.

DATA MODE:
  If ETHERSCAN_API_KEY is set → fetch REAL_BLOCKCHAIN data for each token.
  Otherwise → generate MOCK data (clearly labeled).

EARLY DETECTION:
  Only events within the first EARLY_HOURS hours of each token's life
  are used (configurable, default 6 hours).
  This is enforced in feature_extractor.py.

Usage (standalone):
    python -m training.build_training_data --out dataset/training_features.csv
"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

# Allow running as script from backend/
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from data import etherscan as eth_api
from data.mock_data import generate_mock_token_data
from features.feature_extractor import (
    EARLY_HOURS_DEFAULT,
    FEATURE_COLUMNS,
    extract_features_from_etherscan,
    extract_features_from_mock,
)

# ---------------------------------------------------------------------------
# Known-legitimate Ethereum tokens (label = 0)
# Source: publicly verified contracts on etherscan.io
# ---------------------------------------------------------------------------

LEGITIMATE_TOKENS: list[dict] = [
    {"address": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "name": "USDC"},
    {"address": "0x514910771af9ca656af840dff83e8264ecf986ca", "name": "LINK"},
    {"address": "0x1f9840a85d5af5bf1d1762f925bdaddc4201f984", "name": "UNI"},
    {"address": "0x7fc66500c84a76ad7e9c93437bfc5ac33e2ddae9", "name": "AAVE"},
    {"address": "0x6b175474e89094c44da98b954eedeac495271d0f", "name": "DAI"},
    {"address": "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599", "name": "WBTC"},
    {"address": "0x9f8f72aa9304c8b593d555f12ef6589cc3a579a2", "name": "MKR"},
    {"address": "0xc00e94cb662c3520282e6f5717214004a7f26888", "name": "COMP"},
    {"address": "0xc011a73ee8576fb46f5e1c5751ca3b9fe0af2a6f", "name": "SNX"},
    {"address": "0xd533a949740bb3306d119cc777fa900ba034cd52", "name": "CRV"},
    {"address": "0x0bc529c00c6401aef6d220be8c6ea1667f6ad93e", "name": "YFI"},
    {"address": "0x4d224452801aced8b2f0aebe155379bb5d594381", "name": "APE"},
    {"address": "0xbb0e17ef65f82ab018d8edd776e8dd940327b28b", "name": "AXS"},
    {"address": "0x7d1afa7b718fb893db30a3abc0cfc608aacfebb0", "name": "MATIC"},
    {"address": "0x95ad61b0a150d79219dcf64e1e6cc01f0b64c4ce", "name": "SHIB"},
    {"address": "0x6810e776880c02933d47db1b9fc05908e5386b96", "name": "GNO"},
    {"address": "0x408e41876cccdc0f92210600ef50372656052a38", "name": "REN"},
    {"address": "0xba100000625a3754423978a60c9317c58a424e3d", "name": "BAL"},
    {"address": "0x4e15361fd6b4bb609fa63c81a2be19d873717870", "name": "FTM"},
    {"address": "0x8290333cef9e6d528dd5618fb97a76f268f3edd4", "name": "ANKR"},
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fetch_real_features(address: str, early_hours: float) -> dict:
    """Fetch real Etherscan data and extract features."""
    transfers   = eth_api.get_token_transfers(address)
    normal_txs  = eth_api.get_normal_transactions(address)
    creation    = eth_api.get_contract_creation(address)
    abi         = eth_api.get_contract_abi(address)

    # Deployer history
    deployer_address = None
    if creation:
        deployer_address = creation.get("contractCreator")
    deployer_txs = eth_api.get_normal_transactions(deployer_address) if deployer_address else []

    return extract_features_from_etherscan(
        token_address=address,
        token_transfers=transfers,
        normal_transactions=normal_txs,
        contract_creation=creation,
        deployer_transactions=deployer_txs,
        contract_abi=abi,
        early_hours=early_hours,
    )


def _fetch_mock_features(address: str, label: int, early_hours: float) -> dict:
    """Generate mock data and extract features."""
    mock = generate_mock_token_data(address, label=label, early_hours=early_hours)
    return extract_features_from_mock(mock)


def _process_address(address: str, label: int, use_real: bool, early_hours: float) -> dict | None:
    """
    Fetch or generate features for one token address.
    Returns None on error (address skipped).
    """
    try:
        if use_real:
            feats = _fetch_real_features(address, early_hours)
        else:
            feats = _fetch_mock_features(address, label, early_hours)
        feats["label"] = label
        return feats
    except Exception as exc:
        print(f"  [SKIP] {address[:10]}... — {exc}")
        return None


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_training_data(
    csv_path: str,
    out_path: str,
    max_rugpull: int = 100,
    max_legit: int = 20,
    early_hours: float = EARLY_HOURS_DEFAULT,
    chain_filter: str = "ETH",
) -> pd.DataFrame:
    """
    Build and save the training feature DataFrame.

    Parameters
    ----------
    csv_path     : path to rugpull_full_dataset_new.csv
    out_path     : path to save resulting CSV
    max_rugpull  : max rug-pull addresses to fetch (to manage API rate limits)
    max_legit    : max legitimate tokens to fetch
    early_hours  : early-detection window
    chain_filter : only use tokens on this chain (ETH by default; BSC addresses
                   won't work with Etherscan API)

    Returns
    -------
    pd.DataFrame with columns = FEATURE_COLUMNS + [label, address, data_mode]
    """
    use_real = eth_api.data_mode() == "REAL_BLOCKCHAIN"
    mode_label = "REAL_BLOCKCHAIN" if use_real else "MOCK"

    print("=" * 60)
    print(f"  Data mode : {mode_label}")
    print(f"  Early detection window : {early_hours} hours")
    print(f"  Chain filter : {chain_filter}")
    print("=" * 60)

    # ---- Load rug-pull addresses ----
    df_raw = pd.read_csv(csv_path)
    df_raw.columns = df_raw.columns.str.strip()

    rugpull_addrs = (
        df_raw[df_raw["Chain"] == chain_filter]["address"]
        .dropna()
        .str.strip()
        .tolist()
    )
    rugpull_addrs = rugpull_addrs[:max_rugpull]
    print(f"\nRug-pull addresses ({chain_filter}): {len(rugpull_addrs)}")

    # ---- Fetch rug-pull features (label = 1) ----
    rows: list[dict] = []
    print("\nFetching rug-pull tokens (label=1)...")
    for i, addr in enumerate(rugpull_addrs):
        print(f"  [{i+1}/{len(rugpull_addrs)}] {addr}")
        row = _process_address(addr, label=1, use_real=use_real, early_hours=early_hours)
        if row:
            rows.append(row)

    # ---- Fetch legitimate token features (label = 0) ----
    legit_subset = LEGITIMATE_TOKENS[:max_legit]
    print(f"\nFetching legitimate tokens (label=0): {len(legit_subset)} tokens")
    for i, token in enumerate(legit_subset):
        addr = token["address"]
        print(f"  [{i+1}/{len(legit_subset)}] {token['name']} ({addr})")
        row = _process_address(addr, label=0, use_real=use_real, early_hours=early_hours)
        if row:
            rows.append(row)

    if not rows:
        raise RuntimeError("No data collected — check API key or mock mode.")

    df = pd.DataFrame(rows)

    # ---- Validate ----
    if "label" not in df.columns or df["label"].nunique() < 2:
        raise RuntimeError(
            "Training data must contain both label=0 and label=1. "
            f"Found labels: {df['label'].unique() if 'label' in df.columns else 'none'}"
        )

    label_counts = df["label"].value_counts()
    print(f"\nLabel distribution:\n{label_counts.to_string()}")
    print(f"Total rows: {len(df)}")

    # ---- Save ----
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    print(f"\nSaved training data to: {out_file}")

    return df


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build LightGBM training dataset")
    parser.add_argument("--csv",         default="../../data/rugpull_full_dataset_new.csv")
    parser.add_argument("--out",         default="../../dataset/training_features.csv")
    parser.add_argument("--max-rugpull", type=int, default=100)
    parser.add_argument("--max-legit",   type=int, default=20)
    parser.add_argument("--early-hours", type=float, default=6.0)
    parser.add_argument("--chain",       default="ETH")
    args = parser.parse_args()

    build_training_data(
        csv_path=args.csv,
        out_path=args.out,
        max_rugpull=args.max_rugpull,
        max_legit=args.max_legit,
        early_hours=args.early_hours,
        chain_filter=args.chain,
    )
