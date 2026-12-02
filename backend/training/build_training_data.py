"""
backend/training/build_training_data.py

Build a real-blockchain training dataset using the active-launch early-life
observation window. Uses the exact same token_collector + feature_extractor
pipeline as live inference.

Features:
  - Reads rug-pull addresses (label=1) from data/rugpull_full_dataset_new.csv
  - Reads non-rug-pull addresses (label=0) from data/legitimate_tokens.csv
    (falling back to the 20 curated LEGITIMATE_TOKENS if the CSV is absent)
  - Supports incremental checkpointing & resume (--resume / --save-every)
  - Refuses silent MOCK fallback unless --allow-mock is explicitly passed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_PROJECT_DIR = _BACKEND_DIR.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from data import etherscan as eth_api
from data.mock_data import generate_mock_token_data
from data.token_collector import collect_token_observation
from features.feature_extractor import (
    EARLY_HOURS_DEFAULT,
    FEATURE_COLUMNS,
    MISSING_SENTINEL,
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

DEFAULT_RUGPULL_CSV = _PROJECT_DIR / "data" / "rugpull_full_dataset_new.csv"
DEFAULT_LEGIT_CSV = _PROJECT_DIR / "data" / "legitimate_tokens.csv"
DEFAULT_OUT_CSV = _PROJECT_DIR / "dataset" / "training_features.csv"


def _is_valid_eth_address(addr: str) -> bool:
    s = str(addr).strip().lower()
    return (
        len(s) == 42
        and s.startswith("0x")
        and all(ch in "0123456789abcdef" for ch in s[2:])
    )


def _fetch_mock_features(address: str, label: int, early_hours: float) -> dict:
    mock = generate_mock_token_data(address, label=label, early_hours=early_hours)
    return extract_features_from_mock(mock)


def _process_address(
    address: str,
    label: int,
    use_real: bool,
    early_hours: float,
    verbose: bool = True,
) -> Optional[dict]:
    try:
        features = (
            collect_token_observation(address, early_hours=early_hours, verbose=verbose)
            if use_real
            else _fetch_mock_features(address, label, early_hours)
        )
        features["label"] = int(label)
        features["address"] = address.lower()
        return features
    except Exception as exc:
        print(f"  [SKIP] {address[:10]}... — {exc}")
        return None


def _load_legit_candidates(
    legit_csv: Optional[str | Path],
    chain_filter: str,
    rugpull_set: set[str],
    max_legit: int,
) -> list[dict]:
    path = Path(legit_csv) if legit_csv else DEFAULT_LEGIT_CSV
    if path.exists():
        df = pd.read_csv(path)
        df.columns = df.columns.astype(str).str.strip()
        if "address" not in df.columns:
            raise ValueError(f"Legitimate token CSV missing 'address' column: {path}")
        if "Chain" in df.columns:
            chain = df["Chain"].astype(str).str.strip().str.upper()
            df = df.loc[chain == chain_filter.upper()]

        candidates: list[dict] = []
        seen: set[str] = set()
        for _, row in df.iterrows():
            addr = str(row["address"]).strip().lower()
            if not _is_valid_eth_address(addr) or addr in seen or addr in rugpull_set:
                continue
            seen.add(addr)
            name = str(row.get("symbol") or row.get("name") or "").strip()
            candidates.append({"address": addr, "name": name})
            if max_legit > 0 and len(candidates) >= max_legit:
                break
        print(f"Loaded {len(candidates)} legitimate tokens from {path}")
        return candidates

    print(
        f"[WARN] {path} not found — using built-in {len(LEGITIMATE_TOKENS)} "
        "LEGITIMATE_TOKENS. Run 'python -m training.collect_legit_tokens' for a larger dataset."
    )
    candidates = [
        t for t in LEGITIMATE_TOKENS
        if t["address"].lower() not in rugpull_set
    ]
    return candidates[:max_legit] if max_legit > 0 else candidates


def _load_existing_checkpoint(
    out_file: Path,
    early_hours: float,
    use_real: bool,
) -> tuple[list[dict], set[str]]:
    if not out_file.exists():
        return [], set()
    try:
        df = pd.read_csv(out_file)
    except Exception as exc:
        print(f"[WARN] Could not read existing checkpoint {out_file}: {exc}")
        return [], set()

    required = set(FEATURE_COLUMNS) | {"address", "label"}
    if not required.issubset(df.columns):
        print("[WARN] Existing CSV has an older feature schema — starting fresh.")
        return [], set()

    if "early_hours" in df.columns:
        df = df[pd.to_numeric(df["early_hours"], errors="coerce") == float(early_hours)]
    if use_real and "data_mode" in df.columns:
        df = df[df["data_mode"] == "REAL_BLOCKCHAIN"]

    if df.empty:
        return [], set()

    df = df.drop_duplicates(subset=["address"], keep="last")
    rows = df.to_dict(orient="records")
    done_addrs = {str(r["address"]).strip().lower() for r in rows}
    print(f"Resuming from checkpoint: {len(rows)} rows already collected.")
    return rows, done_addrs


def _save_dataframe(rows: list[dict], out_file: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for column in FEATURE_COLUMNS:
        if column not in df.columns:
            df[column] = MISSING_SENTINEL
    df = df.drop_duplicates(subset=["address"], keep="last")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    return df


def build_training_data(
    csv_path: str = str(DEFAULT_RUGPULL_CSV),
    out_path: str = str(DEFAULT_OUT_CSV),
    legit_csv_path: Optional[str] = None,
    max_rugpull: int = 500,
    max_legit: int = 500,
    early_hours: float = EARLY_HOURS_DEFAULT,
    chain_filter: str = "ETH",
    resume: bool = True,
    save_every: int = 10,
    allow_mock: bool = False,
) -> pd.DataFrame:
    if early_hours <= 0:
        raise ValueError("early_hours must be greater than zero")

    use_real = eth_api.data_mode() == "REAL_BLOCKCHAIN"
    if not use_real and not allow_mock:
        raise RuntimeError(
            "ETHERSCAN_API_KEY is not set. Real blockchain data is required for "
            "training (pass --allow-mock only for synthetic pipeline smoke tests)."
        )

    print("=" * 60)
    print(f"  Data mode              : {'REAL_BLOCKCHAIN' if use_real else 'MOCK'}")
    print(f"  Early detection window : {early_hours} hours (launch-anchored)")
    print(f"  Chain filter           : {chain_filter}")
    print(f"  Resume checkpoint      : {resume}")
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

    all_rugpull_set: set[str] = set()
    unique_addresses: list[str] = []
    for address in addresses:
        key = address.lower()
        if _is_valid_eth_address(key) and key not in all_rugpull_set:
            all_rugpull_set.add(key)
            unique_addresses.append(key)

    rugpull_addresses = (
        unique_addresses[:max_rugpull] if max_rugpull > 0 else unique_addresses
    )
    legit_candidates = _load_legit_candidates(
        legit_csv_path, chain_filter, all_rugpull_set, max_legit
    )

    out_file = Path(out_path)
    if resume:
        rows, done_addrs = _load_existing_checkpoint(out_file, early_hours, use_real)
    else:
        rows, done_addrs = [], set()

    pending_rug = [a for a in rugpull_addresses if a not in done_addrs]
    pending_legit = [t for t in legit_candidates if t["address"] not in done_addrs]

    print(
        f"\nRug-pull targets: {len(rugpull_addresses)} "
        f"(pending={len(pending_rug)}, cached={len(rugpull_addresses) - len(pending_rug)})"
    )
    print(
        f"Legitimate targets: {len(legit_candidates)} "
        f"(pending={len(pending_legit)}, cached={len(legit_candidates) - len(pending_legit)})"
    )

    new_since_save = 0

    def _maybe_flush():
        nonlocal new_since_save
        if save_every > 0 and new_since_save >= save_every:
            _save_dataframe(rows, out_file)
            new_since_save = 0

    if pending_rug:
        print("\nFetching rug-pull tokens (label=1)...")
        for i, address in enumerate(pending_rug, 1):
            print(f"  [{i}/{len(pending_rug)}] {address}")
            row = _process_address(address, 1, use_real, early_hours)
            if row is not None:
                rows.append(row)
                done_addrs.add(address)
                new_since_save += 1
                _maybe_flush()

    if pending_legit:
        print(f"\nFetching legitimate tokens (label=0): {len(pending_legit)} pending")
        for i, token in enumerate(pending_legit, 1):
            address = token["address"]
            label_name = token.get("name") or address[:10]
            print(f"  [{i}/{len(pending_legit)}] {label_name} ({address})")
            row = _process_address(address, 0, use_real, early_hours)
            if row is not None:
                row["token_name"] = token.get("name", "")
                rows.append(row)
                done_addrs.add(address)
                new_since_save += 1
                _maybe_flush()

    if not rows:
        raise RuntimeError("No rows collected. Check Etherscan API key and source data.")

    df = _save_dataframe(rows, out_file)
    if df["label"].nunique() != 2:
        raise RuntimeError(
            f"Both classes are required; collected labels: {df['label'].value_counts().to_dict()}"
        )

    print("\nFeature coverage summary:")
    for column in FEATURE_COLUMNS:
        numeric = pd.to_numeric(df[column], errors="coerce")
        available = numeric.notna() & (numeric != MISSING_SENTINEL)
        print(
            f"  {column:<34} available={int(available.sum()):>4}/{len(df)} "
            f"unique={numeric[available].nunique()}"
        )

    print("\nLabel distribution:")
    print(df["label"].value_counts().sort_index().to_string())
    print(f"Total rows: {len(df)}")
    print(f"Saved training data to: {out_file.resolve()}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build launch-anchored early-life rug-pull training data"
    )
    parser.add_argument("--csv", default=str(DEFAULT_RUGPULL_CSV))
    parser.add_argument("--legit-csv", default=str(DEFAULT_LEGIT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT_CSV))
    parser.add_argument("--max-rugpull", type=int, default=500, help="0 = all")
    parser.add_argument("--max-legit", type=int, default=500, help="0 = all")
    parser.add_argument("--early-hours", type=float, default=EARLY_HOURS_DEFAULT)
    parser.add_argument("--chain", default="ETH")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--allow-mock", action="store_true")
    args = parser.parse_args()

    build_training_data(
        csv_path=args.csv,
        out_path=args.out,
        legit_csv_path=args.legit_csv,
        max_rugpull=args.max_rugpull,
        max_legit=args.max_legit,
        early_hours=args.early_hours,
        chain_filter=args.chain,
        resume=not args.no_resume,
        save_every=args.save_every,
        allow_mock=args.allow_mock,
    )
