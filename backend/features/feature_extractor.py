"""
features/feature_extractor.py
------------------------------
Converts raw blockchain data (from Etherscan or mock) into the numerical
feature vector that LightGBM consumes.

Early-detection window:
  Only blockchain events within the first EARLY_HOURS hours of a token's
  life are used. This is the configurable N from the project spec.
  Default: 6 hours.

Feature schema is saved to models/feature_schema.json so that inference
always uses the exact same features and column order as training.

Features that CANNOT be computed from available data are set to -1.0
(missing sentinel). LightGBM handles missing values natively, but we fill
them explicitly so the schema is always complete.

Unavailable features (requires TheGraph / DEX data):
  - lp_lock_status
  - liquidity_removal_velocity
"""

import math
from typing import Optional

# ---------------------------------------------------------------------------
# Feature schema — single source of truth for column order
# ---------------------------------------------------------------------------

FEATURE_COLUMNS: list[str] = [
    "num_transfers",
    "num_unique_holders",
    "num_unique_senders",
    "holder_concentration",
    "gini_coefficient",
    "deployer_tx_count",
    "avg_tx_value_eth",
    "contract_age_days",
    "mint_flag",
    "pause_flag",
    # Future features — set to -1 until DEX/TheGraph data is available
    "lp_lock_status",
    "liquidity_removal_velocity",
]

MISSING_SENTINEL = -1.0          # value used when a feature cannot be computed
EARLY_HOURS_DEFAULT = 6.0        # configurable early-detection window


# ---------------------------------------------------------------------------
# Gini coefficient helper
# ---------------------------------------------------------------------------

def _gini(values: list[float]) -> float:
    """
    Compute the Gini coefficient of a list of positive values.
    Returns 0.0 for empty or all-zero lists.

    Gini = 0 → perfect equality, Gini = 1 → perfect inequality.
    High Gini in token transfers → supply concentrated in few wallets → red flag.
    """
    if not values or sum(values) == 0:
        return 0.0
    arr = sorted(values)
    n = len(arr)
    total = sum(arr)
    cumulative = 0.0
    weighted_sum = 0.0
    for i, v in enumerate(arr):
        cumulative += v
        weighted_sum += (2 * (i + 1) - n - 1) * v
    return weighted_sum / (n * total)


# ---------------------------------------------------------------------------
# Feature extraction from real Etherscan data
# ---------------------------------------------------------------------------

def extract_features_from_etherscan(
    token_address: str,
    token_transfers: list[dict],
    normal_transactions: list[dict],
    contract_creation: Optional[dict],
    deployer_transactions: list[dict],
    contract_abi: Optional[list],
    early_hours: float = EARLY_HOURS_DEFAULT,
) -> dict:
    """
    Extract numerical features from real Etherscan API results.

    Parameters
    ----------
    token_address       : contract address (for reference)
    token_transfers     : list of ERC-20 transfer dicts from Etherscan tokentx
    normal_transactions : normal txs for the contract address (txlist)
    contract_creation   : contract creation info dict from Etherscan
    deployer_transactions: normal txs for the deployer wallet
    contract_abi        : parsed ABI list (may be None if unverified)
    early_hours         : only use events within this many hours of creation

    Returns
    -------
    dict of feature_name → float, matching FEATURE_COLUMNS order.
    Includes metadata keys: address, data_mode, early_hours.
    """
    features: dict = {col: MISSING_SENTINEL for col in FEATURE_COLUMNS}
    features["address"]    = token_address
    features["data_mode"]  = "REAL_BLOCKCHAIN"
    features["early_hours"] = early_hours

    # ---- Determine creation timestamp ----
    creation_ts: Optional[int] = None
    if contract_creation:
        # Try to get timestamp from normal txs (first tx = creation)
        pass  # fallback below

    if token_transfers:
        creation_ts = int(token_transfers[0].get("timeStamp", 0))
    elif normal_transactions:
        creation_ts = int(normal_transactions[0].get("timeStamp", 0))

    # ---- Filter to early-detection window ----
    cutoff_ts = (creation_ts + int(early_hours * 3600)) if creation_ts else None

    def _in_window(tx: dict) -> bool:
        if cutoff_ts is None:
            return True
        return int(tx.get("timeStamp", 0)) <= cutoff_ts

    early_transfers = [t for t in token_transfers if _in_window(t)]
    early_txs       = [t for t in normal_transactions if _in_window(t)]

    # ---- num_transfers ----
    features["num_transfers"] = float(len(early_transfers))

    # ---- num_unique_holders / senders ----
    holders = set(t.get("to", "").lower() for t in early_transfers if t.get("to"))
    senders = set(t.get("from", "").lower() for t in early_transfers if t.get("from"))
    features["num_unique_holders"] = float(len(holders))
    features["num_unique_senders"] = float(len(senders))

    # ---- holder_concentration (top holder share of total value transferred) ----
    holder_totals: dict[str, float] = {}
    total_value = 0.0
    for t in early_transfers:
        addr = t.get("to", "").lower()
        val = float(t.get("value", 0)) / 1e18   # convert from wei
        if addr:
            holder_totals[addr] = holder_totals.get(addr, 0.0) + val
            total_value += val

    if total_value > 0 and holder_totals:
        top_val = max(holder_totals.values())
        features["holder_concentration"] = round(top_val / total_value, 6)
    else:
        features["holder_concentration"] = MISSING_SENTINEL

    # ---- gini_coefficient ----
    if holder_totals:
        features["gini_coefficient"] = round(_gini(list(holder_totals.values())), 6)

    # ---- contract_age_days (at time of first transfer, relative to now) ----
    if creation_ts:
        import time
        age_seconds = time.time() - creation_ts
        features["contract_age_days"] = round(age_seconds / 86400, 2)

    # ---- avg_tx_value_eth (normal transactions in early window) ----
    if early_txs:
        vals = [float(t.get("value", 0)) / 1e18 for t in early_txs]
        features["avg_tx_value_eth"] = round(sum(vals) / len(vals), 6)

    # ---- deployer_tx_count ----
    features["deployer_tx_count"] = float(len(deployer_transactions))

    # ---- mint_flag / pause_flag (from ABI function names) ----
    if contract_abi:
        function_names = {
            item.get("name", "").lower()
            for item in contract_abi
            if item.get("type") == "function"
        }
        features["mint_flag"]  = 1.0 if any("mint" in n for n in function_names) else 0.0
        features["pause_flag"] = 1.0 if any("pause" in n for n in function_names) else 0.0
    else:
        # ABI not verified — mark as unknown (use 0; can't confirm presence)
        features["mint_flag"]  = 0.0
        features["pause_flag"] = 0.0

    # lp_lock_status and liquidity_removal_velocity remain -1 (DEX data needed)

    return features


# ---------------------------------------------------------------------------
# Feature extraction from mock data
# ---------------------------------------------------------------------------

def extract_features_from_mock(mock_data: dict) -> dict:
    """
    Pass-through: mock data already has feature-ready values.
    Ensures the returned dict has all FEATURE_COLUMNS keys.
    """
    features: dict = {col: MISSING_SENTINEL for col in FEATURE_COLUMNS}
    features["address"]    = mock_data.get("address", "")
    features["data_mode"]  = "MOCK"
    features["early_hours"] = mock_data.get("early_hours", EARLY_HOURS_DEFAULT)

    for col in FEATURE_COLUMNS:
        if col in mock_data:
            features[col] = float(mock_data[col])

    return features


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def build_feature_vector(features: dict) -> list[float]:
    """
    Convert a feature dict → list of floats in FEATURE_COLUMNS order.
    This is what LightGBM receives.
    """
    return [float(features.get(col, MISSING_SENTINEL)) for col in FEATURE_COLUMNS]
