"""
backend/training/build_training_data.py

Build a real-blockchain training dataset using a completed early-life window.
Uses the same feature extractor and DEX collector as prediction.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_PROJECT_DIR = _BACKEND_DIR.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from data import etherscan as eth_api
from data.dex_features import calculate_uniswap_v2_liquidity_features
from data.mock_data import generate_mock_token_data
from features.feature_extractor import (
    EARLY_HOURS_DEFAULT,
    FEATURE_COLUMNS,
    extract_features_from_etherscan,
    extract_features_from_mock,
)


LEGITIMATE_TOKENS = [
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


def _block_timestamp(block: dict) -> int:
    value = block.get("timestamp")
    if value is None:
        raise ValueError("Cutoff block response has no timestamp")
    value = str(value)
    return int(value, 16) if value.startswith("0x") else int(value)


def _fetch_real_features(address: str, early_hours: float) -> dict:
    creation = eth_api.get_contract_creation(address)
    if not creation:
        raise ValueError("Contract creation record not found")

    deployment_timestamp, deployment_block = eth_api.get_contract_deployment_info(creation)
    cutoff_timestamp = deployment_timestamp + int(early_hours * 3600)

    if cutoff_timestamp > int(time.time()):
        raise ValueError(
            f"Observation window is not complete: token is younger than "
            f"{early_hours:g} hours."
        )

    cutoff_block = eth_api.get_block_number_by_timestamp(cutoff_timestamp)
    if cutoff_block < deployment_block:
        raise ValueError("Cutoff block precedes deployment block")

    cutoff_block_data = eth_api.get_block_by_number(cutoff_block)
    if not cutoff_block_data:
        raise ValueError("Could not retrieve cutoff block")
    analysis_timestamp = _block_timestamp(cutoff_block_data)

    transfers = eth_api.get_token_transfers(
        address, start_block=deployment_block, end_block=cutoff_block
    )
    contract_txs = eth_api.get_normal_transactions(
        address, start_block=deployment_block, end_block=cutoff_block
    )

    deployer = creation.get("contractCreator") or creation.get("contractcreator")
    if not deployer:
        raise ValueError("Contract creator address missing")
    deployer_txs = eth_api.get_normal_transactions(
        deployer, start_block=deployment_block, end_block=cutoff_block
    )
    abi = eth_api.get_contract_abi(address)

    dex_metrics = None
    try:
        dex_metrics = calculate_uniswap_v2_liquidity_features(
            token_address=address,
            deployment_block=deployment_block,
            cutoff_block=cutoff_block,
            early_hours=early_hours,
        )
    except Exception as exc:
        print(f"      [WARN] DEX collection failed: {exc}")

    print(
        f"      Blocks {deployment_block:,}–{cutoff_block:,} | "
        f"transfers={len(transfers):,} | deployer txs={len(deployer_txs):,} | "
        f"holders={dex_metrics.get('uniswap_v2_pair_count', 0) if dex_metrics else 'DEX unavailable'}"
    )
    if dex_metrics:
        print(
            f"      DEX status={dex_metrics.get('dex_data_status')} | "
            f"pair_found={dex_metrics.get('dex_pair_found')} | "
            f"removal_velocity={dex_metrics.get('liquidity_removal_velocity')}"
        )

    features = extract_features_from_etherscan(
        token_address=address,
        token_transfers=transfers,
        normal_transactions=contract_txs,
        contract_creation=creation,
        deployer_transactions=deployer_txs,
        contract_abi=abi,
        early_hours=early_hours,
        deployment_timestamp=deployment_timestamp,
        analysis_timestamp=analysis_timestamp,
        dex_metrics=dex_metrics,
        lp_lock_records=None,
        total_lp_supply=None,
    )

    features["deployment_block"] = deployment_block
    features["cutoff_block"] = cutoff_block
    features["holder_balance_status"] = features.get("holder_balance_status", "unknown")
    if len(transfers) and len(transfers) % 1000 == 0:
        features["transfer_count_page_boundary_warning"] = True
        print(
            "      [WARN] Transfer count is an exact multiple of 1,000. "
            "Inspect pagination diagnostics before treating it as complete."
        )
    else:
        features["transfer_count_page_boundary_warning"] = False
    if len(deployer_txs) and len(deployer_txs) % 1000 == 0:
        features["deployer_count_page_boundary_warning"] = True
        print(
            "      [WARN] Deployer transaction count is an exact multiple of 1,000."
        )
    else:
        features["deployer_count_page_boundary_warning"] = False

    return features


def _fetch_mock_features(address: str, label: int, early_hours: float) -> dict:
    mock = generate_mock_token_data(address, label=label, early_hours=early_hours)
    return extract_features_from_mock(mock)


def _process_address(address: str, label: int, use_real: bool, early_hours: float):
    try:
        features = (
            _fetch_real_features(address, early_hours)
            if use_real
            else _fetch_mock_features(address, label, early_hours)
        )
        features["label"] = int(label)
        features["address"] = address.lower()
        return features
    except Exception as exc:
        print(f"  [SKIP] {address[:10]}... — {exc}")
        return None


def build_training_data(
    csv_path: str,
    out_path: str,
    max_rugpull: int = 100,
    max_legit: int = 20,
    early_hours: float = EARLY_HOURS_DEFAULT,
    chain_filter: str = "ETH",
) -> pd.DataFrame:
    if early_hours <= 0:
        raise ValueError("early_hours must be greater than zero")
    use_real = eth_api.data_mode() == "REAL_BLOCKCHAIN"
    print("=" * 60)
    print(f"  Data mode : {'REAL_BLOCKCHAIN' if use_real else 'MOCK'}")
    print(f"  Early detection window : {early_hours} hours")
    print(f"  Chain filter : {chain_filter}")
    print("=" * 60)

    source = Path(csv_path)
    if not source.exists():
        raise FileNotFoundError(f"Rug-pull CSV not found: {source}")
    raw = pd.read_csv(source)
    raw.columns = raw.columns.astype(str).str.strip()
    missing = {"Chain", "address"} - set(raw.columns)
    if missing:
        raise ValueError(f"Input CSV missing columns: {sorted(missing)}")

    chain = raw["Chain"].astype(str).str.strip().str.upper()
    addresses = raw.loc[chain == chain_filter.upper(), "address"].dropna().astype(str).str.strip()

    unique_addresses = []
    seen = set()
    for address in addresses:
        key = address.lower()
        if len(key) == 42 and key.startswith("0x") and key not in seen:
            seen.add(key)
            unique_addresses.append(address)
    rugpull_addresses = unique_addresses[:max_rugpull]

    print(f"\nRug-pull addresses ({chain_filter}): {len(rugpull_addresses)}")
    rows = []
    print("\nFetching rug-pull tokens (label=1)...")
    for i, address in enumerate(rugpull_addresses, 1):
        print(f"  [{i}/{len(rugpull_addresses)}] {address}")
        row = _process_address(address, 1, use_real, early_hours)
        if row is not None:
            rows.append(row)

    legit_subset = LEGITIMATE_TOKENS[:max_legit]
    print(f"\nFetching legitimate tokens (label=0): {len(legit_subset)} tokens")
    for i, token in enumerate(legit_subset, 1):
        address = token["address"]
        if address.lower() in seen:
            print(f"  [SKIP] {token['name']} also appears in rug-pull labels")
            continue
        print(f"  [{i}/{len(legit_subset)}] {token['name']} ({address})")
        row = _process_address(address, 0, use_real, early_hours)
        if row is not None:
            row["token_name"] = token["name"]
            rows.append(row)

    if not rows:
        raise RuntimeError("No rows collected. Check Etherscan API key and source data.")

    df = pd.DataFrame(rows)
    if df["label"].nunique() != 2:
        raise RuntimeError(
            f"Both classes are required; collected labels: {df['label'].value_counts().to_dict()}"
        )

    for column in FEATURE_COLUMNS:
        if column not in df.columns:
            df[column] = -1.0

    # Fail early if a model feature has no measured values at all.
    for column in FEATURE_COLUMNS:
        numeric = pd.to_numeric(df[column], errors="coerce")
        available = numeric.notna() & (numeric != -1.0)
        print(
            f"  {column:<34} available={int(available.sum()):>3}/{len(df)} "
            f"unique={numeric[available].nunique()}"
        )

    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    print("\nLabel distribution:")
    print(df["label"].value_counts().sort_index().to_string())
    print(f"Total rows: {len(df)}")
    print(f"Saved training data to: {output.resolve()}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build early-life rug-pull training data")
    parser.add_argument("--csv", default=str(_PROJECT_DIR / "data" / "rugpull_full_dataset_new.csv"))
    parser.add_argument("--out", default=str(_PROJECT_DIR / "dataset" / "training_features.csv"))
    parser.add_argument("--max-rugpull", type=int, default=100)
    parser.add_argument("--max-legit", type=int, default=20)
    parser.add_argument("--early-hours", type=float, default=6.0)
    parser.add_argument("--chain", default="ETH")
    args = parser.parse_args()
    build_training_data(
        csv_path=args.csv,
        out_path=args.out,
        max_rugpull=args.max_rugpull,
        max_legit=args.max_legit,
        early_hours=args.early_hours,
        chain_filter=args.chain,
    )
