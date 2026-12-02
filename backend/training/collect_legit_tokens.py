"""
backend/training/collect_legit_tokens.py

Collect a large list of verified, non-rug-pull Ethereum mainnet ERC-20 tokens
and save them to data/legitimate_tokens.csv for balanced model training.

Sources (queried over HTTPS):
  1. Uniswap Default & Extended Token Lists
  2. CoinGecko Ethereum Token List
  3. 1inch Ethereum Token List

All addresses are:
  - Filtered to Ethereum mainnet (chainId == 1)
  - Validated as 42-char 0x hex addresses
  - Deduplicated (case-insensitive)
  - Strictly excluded if present in data/rugpull_full_dataset_new.csv

Usage (from backend/):
    python -m training.collect_legit_tokens
    python -m training.collect_legit_tokens --max-tokens 2500
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import requests

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_PROJECT_DIR = _BACKEND_DIR.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from training.build_training_data import LEGITIMATE_TOKENS

DEFAULT_RUGPULL_CSV = _PROJECT_DIR / "data" / "rugpull_full_dataset_new.csv"
DEFAULT_OUTPUT_CSV = _PROJECT_DIR / "data" / "legitimate_tokens.csv"

TOKEN_LIST_SOURCES = [
    ("uniswap_default", "https://tokens.uniswap.org"),
    ("coingecko_eth", "https://tokens.coingecko.com/uniswap/all.json"),
    ("1inch_eth", "https://tokens.1inch.io/v1.2/1"),
]

_ETH_ADDRESS_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")

# Exclude wrapped/native zero sentinels that are not standard ERC-20 launches.
EXCLUDED_ADDRESSES = {
    "0x0000000000000000000000000000000000000000",
    "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
}


def _load_rugpull_addresses(rugpull_csv: Path) -> set[str]:
    if not rugpull_csv.exists():
        return set()
    df = pd.read_csv(rugpull_csv)
    df.columns = df.columns.astype(str).str.strip()
    if "address" not in df.columns:
        return set()
    return {
        str(addr).strip().lower()
        for addr in df["address"].dropna()
        if _ETH_ADDRESS_RE.match(str(addr).strip())
    }


def _parse_token_list_payload(source_name: str, payload: dict) -> list[dict]:
    records: list[dict] = []
    if isinstance(payload, dict) and isinstance(payload.get("tokens"), list):
        for item in payload["tokens"]:
            if not isinstance(item, dict):
                continue
            if int(item.get("chainId", 1)) != 1:
                continue
            addr = str(item.get("address", "")).strip()
            if _ETH_ADDRESS_RE.match(addr):
                records.append({
                    "Chain": "ETH",
                    "address": addr.lower(),
                    "symbol": str(item.get("symbol", "")).strip(),
                    "name": str(item.get("name", "")).strip(),
                    "source": source_name,
                })
    elif isinstance(payload, dict):
        # 1inch-style {address: {symbol, name, ...}} map
        for addr_key, item in payload.items():
            if not isinstance(item, dict):
                continue
            addr = str(item.get("address", addr_key)).strip()
            if _ETH_ADDRESS_RE.match(addr):
                records.append({
                    "Chain": "ETH",
                    "address": addr.lower(),
                    "symbol": str(item.get("symbol", "")).strip(),
                    "name": str(item.get("name", "")).strip(),
                    "source": source_name,
                })
    return records


def collect_legitimate_tokens(
    rugpull_csv: Path = DEFAULT_RUGPULL_CSV,
    out_csv: Path = DEFAULT_OUTPUT_CSV,
    max_tokens: int = 2500,
    timeout: int = 30,
) -> pd.DataFrame:
    rugpull_addrs = _load_rugpull_addresses(rugpull_csv)
    print(f"Loaded {len(rugpull_addrs)} known rug-pull addresses to exclude.")

    collected: list[dict] = []
    seen: set[str] = set()

    def _add_record(rec: dict):
        addr = rec["address"].lower()
        if addr in seen or addr in rugpull_addrs or addr in EXCLUDED_ADDRESSES:
            return
        if not _ETH_ADDRESS_RE.match(addr):
            return
        seen.add(addr)
        collected.append(rec)

    # Seed with the curated baseline blue-chips first.
    for token in LEGITIMATE_TOKENS:
        _add_record({
            "Chain": "ETH",
            "address": token["address"].lower(),
            "symbol": token["name"],
            "name": token["name"],
            "source": "curated_baseline",
        })

    for source_name, url in TOKEN_LIST_SOURCES:
        if len(collected) >= max_tokens:
            break
        try:
            print(f"Fetching {source_name} from {url} ...")
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            parsed = _parse_token_list_payload(source_name, resp.json())
            before = len(collected)
            for rec in parsed:
                if len(collected) >= max_tokens:
                    break
                _add_record(rec)
            print(f"  Added {len(collected) - before} new tokens (total={len(collected)})")
        except Exception as exc:
            print(f"  [WARN] Failed to fetch {source_name}: {exc}")

    df = pd.DataFrame(collected)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(df)} legitimate ETH tokens to: {out_csv.resolve()}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect verified non-rug-pull Ethereum tokens for training"
    )
    parser.add_argument("--rugpull-csv", default=str(DEFAULT_RUGPULL_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT_CSV))
    parser.add_argument("--max-tokens", type=int, default=2500)
    args = parser.parse_args()

    collect_legitimate_tokens(
        rugpull_csv=Path(args.rugpull_csv),
        out_csv=Path(args.out),
        max_tokens=args.max_tokens,
    )
