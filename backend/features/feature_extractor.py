"""
backend/features/feature_extractor.py

Feature extraction for the early-life Ethereum rug-pull detector.

All training and inference features are derived from the same first-N-hours
observation window after contract deployment.

Feature policy:
- Holder concentration/Gini are reconstructed from net ERC-20 balances using
  Transfer events (incoming minus outgoing), not recipient transfer volume.
- Missing/unverifiable values use -1.0 and are converted to NaN by the trainer.
- contract_age_days, avg_tx_value_eth and lp_lock_percentage are deliberately
  excluded from the model schema for this version:
    * fixed six-hour age is not discriminative;
    * native ETH transaction value is not an ERC-20 transfer measure;
    * no verified LP locker discovery adapter is currently connected.
"""

from __future__ import annotations

import math
from typing import Optional


FEATURE_COLUMNS: list[str] = [
    "num_transfers",
    "transfers_first_hour",
    "early_transfer_ratio",
    "num_unique_holders",
    "num_unique_senders",
    "holder_concentration",
    "gini_coefficient",
    "deployer_tx_count",
    "deployer_pre_tx_count",
    "deploy_to_launch_delay_hours",
    "is_contract_verified",
    "mint_flag",
    "pause_flag",
    "blacklist_flag",
    "tax_modify_flag",
    "dex_pair_found",
    "lp_mint_count",
    "lp_burn_count",
    "net_liquidity_retained_ratio",
    "liquidity_removed_ratio",
    "liquidity_removal_velocity",
]

MISSING_SENTINEL = -1.0
EARLY_HOURS_DEFAULT = 6.0
ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"


def _safe_float(value, default=None):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_timestamp(value):
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _valid_address(value: str) -> bool:
    if not isinstance(value, str):
        return False
    value = value.lower()
    return (
        len(value) == 42
        and value.startswith("0x")
        and all(ch in "0123456789abcdef" for ch in value[2:])
    )


def _normalise_address(value) -> str:
    if not isinstance(value, str):
        return ""
    value = value.strip().lower()
    return value if _valid_address(value) else ""


def _event_identity(tx: dict) -> tuple:
    """Stable-ish identity to prevent duplicated API pages inflating counts."""
    tx_hash = str(tx.get("hash") or tx.get("transactionHash") or "").lower()
    log_index = str(tx.get("logIndex") or tx.get("transactionIndex") or "")
    if tx_hash and log_index:
        return tx_hash, log_index
    return (
        tx_hash,
        str(tx.get("blockNumber") or ""),
        str(tx.get("from") or "").lower(),
        str(tx.get("to") or "").lower(),
        str(tx.get("value") or ""),
    )


def _deduplicate_transfers(transfers: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for tx in transfers:
        if not isinstance(tx, dict):
            continue
        key = _event_identity(tx)
        if key in seen:
            continue
        seen.add(key)
        unique.append(tx)
    return unique


def _gini_nonnegative(values: list[int]) -> float:
    """
    Gini coefficient for non-negative integer balances.
    Zero balances are omitted because holders are wallets with positive
    balances at the end of the observation window.
    """
    arr = sorted(int(v) for v in values if v > 0)
    if not arr:
        return MISSING_SENTINEL
    total = sum(arr)
    n = len(arr)
    if total <= 0 or n == 0:
        return MISSING_SENTINEL
    weighted = sum((2 * (i + 1) - n - 1) * value
                   for i, value in enumerate(arr))
    return float(weighted / (n * total))


def reconstruct_net_token_balances(
    transfers: list[dict],
    deployment_timestamp: int,
    analysis_timestamp: int,
) -> dict:
    """
    Reconstruct net wallet balances from ERC-20 Transfer events in the
    observation window.

    Etherscan tokentx `value` is the raw integer token amount. All balances
    belong to the same token, so token decimals cancel in concentration/Gini
    ratios and need not be applied.

    If a wallet's reconstructed balance becomes negative, the transfer
    history is treated as incomplete/unreliable and concentration/Gini are
    marked unavailable rather than silently clipping the balance.
    """
    balances: dict[str, int] = {}
    senders: set[str] = set()
    valid_events = []
    malformed_events = 0

    for tx in _deduplicate_transfers(transfers if isinstance(transfers, list) else []):
        ts = _safe_timestamp(tx.get("timeStamp"))
        if ts is None or ts < deployment_timestamp or ts > analysis_timestamp:
            continue

        sender = _normalise_address(tx.get("from"))
        recipient = _normalise_address(tx.get("to"))

        try:
            amount = int(str(tx.get("value", "0")), 10)
        except (TypeError, ValueError, OverflowError):
            malformed_events += 1
            continue

        if amount < 0:
            malformed_events += 1
            continue

        # A zero-value Transfer is still an event, but changes no balance.
        if sender and sender != ZERO_ADDRESS:
            balances[sender] = balances.get(sender, 0) - amount
            senders.add(sender)

        if recipient and recipient != ZERO_ADDRESS:
            balances[recipient] = balances.get(recipient, 0) + amount

        valid_events.append(tx)

    negative_wallets = [wallet for wallet, balance in balances.items() if balance < 0]
    positive_balances = [balance for balance in balances.values() if balance > 0]

    result = {
        "num_transfers": len(valid_events),
        "num_unique_senders": len(senders),
        "num_unique_holders": len(positive_balances),
        "holder_concentration": MISSING_SENTINEL,
        "gini_coefficient": MISSING_SENTINEL,
        "holder_balance_status": "ok",
        "holder_balance_negative_wallets": len(negative_wallets),
        "malformed_transfer_events": malformed_events,
    }

    if malformed_events:
        result["holder_balance_status"] = "malformed_transfer_values"

    if negative_wallets:
        result["holder_balance_status"] = "negative_balance_detected"
        return result

    total_balance = sum(positive_balances)
    if total_balance <= 0 or not positive_balances:
        result["holder_balance_status"] = "no_positive_balances"
        return result

    result["holder_concentration"] = float(
        max(positive_balances) / total_balance
    )
    result["gini_coefficient"] = _gini_nonnegative(positive_balances)
    return result


def calculate_liquidity_features(dex_metrics: Optional[dict]) -> dict:
    """Normalize DEX feature values while preserving unavailable sentinels."""
    result = {
        "dex_pair_found": MISSING_SENTINEL,
        "lp_mint_count": MISSING_SENTINEL,
        "lp_burn_count": MISSING_SENTINEL,
        "net_liquidity_retained_ratio": MISSING_SENTINEL,
        "liquidity_removed_ratio": MISSING_SENTINEL,
        "liquidity_removal_velocity": MISSING_SENTINEL,
    }
    if not isinstance(dex_metrics, dict):
        return result

    pair_found = _safe_float(dex_metrics.get("dex_pair_found"))
    if pair_found in (0.0, 1.0):
        result["dex_pair_found"] = pair_found

    if pair_found == 1.0:
        for count_key in ("lp_mint_count", "lp_burn_count"):
            val = _safe_float(dex_metrics.get(count_key))
            if val is not None and val >= 0:
                result[count_key] = val

    for key in (
        "net_liquidity_retained_ratio",
        "liquidity_removed_ratio",
        "liquidity_removal_velocity",
    ):
        value = _safe_float(dex_metrics.get(key))
        if value is not None and value >= 0:
            result[key] = value

    return result


def extract_features_from_etherscan(
    token_address: str,
    token_transfers: list[dict],
    normal_transactions: list[dict],
    contract_creation: Optional[dict],
    deployer_transactions: list[dict],
    contract_abi: Optional[list],
    early_hours: float = EARLY_HOURS_DEFAULT,
    deployment_timestamp: Optional[int] = None,
    analysis_timestamp: Optional[int] = None,
    anchor_timestamp: Optional[int] = None,
    anchor_type: str = "deployment",
    deployer_pre_tx_count: Optional[int] = None,
    lp_lock_records: Optional[list[dict]] = None,
    total_lp_supply: Optional[int] = None,
    dex_metrics: Optional[dict] = None,
) -> dict:
    """
    Extract model features for the same first-N-hours active-launch window in
    training and inference.

    Balances are reconstructed from deployment_timestamp through effective_cutoff
    so pre-LP token mints to the deployer do not cause false negative balances.
    Activity and DEX velocity metrics are measured inside [anchor_timestamp,
    effective_cutoff], where anchor_timestamp is ideally the first DEX Mint.
    """
    if not _valid_address(token_address):
        raise ValueError(f"Invalid Ethereum contract address: {token_address}")
    if early_hours <= 0:
        raise ValueError("early_hours must be greater than zero")
    if deployment_timestamp is None:
        raise ValueError("Verified deployment_timestamp is required")

    deployment_timestamp = _safe_timestamp(deployment_timestamp)
    if deployment_timestamp is None:
        raise ValueError("Invalid deployment timestamp")

    if anchor_timestamp is None:
        anchor_timestamp = deployment_timestamp
    anchor_timestamp = _safe_timestamp(anchor_timestamp)
    if anchor_timestamp is None or anchor_timestamp < deployment_timestamp:
        raise ValueError("Invalid anchor timestamp")

    intended_cutoff = anchor_timestamp + int(early_hours * 3600)
    if analysis_timestamp is None:
        analysis_timestamp = intended_cutoff
    analysis_timestamp = _safe_timestamp(analysis_timestamp)
    if analysis_timestamp is None or analysis_timestamp < anchor_timestamp:
        raise ValueError("Invalid analysis timestamp")

    effective_cutoff = min(intended_cutoff, analysis_timestamp)
    first_hour_cutoff = min(effective_cutoff, anchor_timestamp + 3600)

    def in_balance_span(tx: dict) -> bool:
        ts = _safe_timestamp(tx.get("timeStamp"))
        return ts is not None and deployment_timestamp <= ts <= effective_cutoff

    def in_active_window(tx: dict) -> bool:
        ts = _safe_timestamp(tx.get("timeStamp"))
        return ts is not None and anchor_timestamp <= ts <= effective_cutoff

    balance_transfers = [
        tx for tx in (token_transfers or [])
        if isinstance(tx, dict) and in_balance_span(tx)
    ]
    balances = reconstruct_net_token_balances(
        balance_transfers,
        deployment_timestamp,
        effective_cutoff,
    )

    active_transfers = _deduplicate_transfers([
        tx for tx in balance_transfers if in_active_window(tx)
    ])
    active_senders = {
        _normalise_address(tx.get("from"))
        for tx in active_transfers
        if _normalise_address(tx.get("from")) not in ("", ZERO_ADDRESS)
    }
    first_hour_transfers = [
        tx for tx in active_transfers
        if (_safe_timestamp(tx.get("timeStamp")) or 0) <= first_hour_cutoff
    ]

    early_deployer_txs = [
        tx for tx in (deployer_transactions or [])
        if isinstance(tx, dict) and in_active_window(tx)
    ]

    features = {column: MISSING_SENTINEL for column in FEATURE_COLUMNS}
    features.update({
        "address": token_address.lower(),
        "data_mode": "REAL_BLOCKCHAIN",
        "early_hours": float(early_hours),
        "observation_hours_actual": round(
            (effective_cutoff - anchor_timestamp) / 3600.0, 4
        ),
        "anchor_type": anchor_type,
        "anchor_timestamp": anchor_timestamp,
        "holder_balance_status": balances["holder_balance_status"],
        "holder_balance_negative_wallets": balances["holder_balance_negative_wallets"],
        "malformed_transfer_events": balances["malformed_transfer_events"],
        "analysis_timestamp": effective_cutoff,
        "deployment_timestamp": deployment_timestamp,
    })

    num_active = len(active_transfers)
    num_first_hour = len(first_hour_transfers)
    features["num_transfers"] = float(num_active)
    features["transfers_first_hour"] = float(num_first_hour)
    features["early_transfer_ratio"] = (
        round(num_first_hour / num_active, 6) if num_active > 0 else 0.0
    )
    features["num_unique_holders"] = float(balances["num_unique_holders"])
    features["num_unique_senders"] = float(len(active_senders))
    features["holder_concentration"] = float(balances["holder_concentration"])
    features["gini_coefficient"] = float(balances["gini_coefficient"])
    features["deployer_tx_count"] = float(len(early_deployer_txs))
    if deployer_pre_tx_count is not None and deployer_pre_tx_count >= 0:
        features["deployer_pre_tx_count"] = float(deployer_pre_tx_count)
    features["deploy_to_launch_delay_hours"] = round(
        max(0.0, (anchor_timestamp - deployment_timestamp) / 3600.0), 4
    )

    verified = isinstance(contract_abi, list)
    features["is_contract_verified"] = 1.0 if verified else 0.0
    if verified:
        function_names = {
            str(item.get("name", "")).lower()
            for item in contract_abi
            if isinstance(item, dict)
            and item.get("type") == "function"
            and item.get("name")
        }
        features["mint_flag"] = float(any("mint" in name for name in function_names))
        features["pause_flag"] = float(any("pause" in name for name in function_names))
        features["blacklist_flag"] = float(
            any(
                kw in name
                for name in function_names
                for kw in ("blacklist", "blocklist", "antibot", "setbot", "freeze")
            )
        )
        features["tax_modify_flag"] = float(
            any(
                kw in name
                for name in function_names
                for kw in (
                    "setfee",
                    "settax",
                    "updatetax",
                    "updatefee",
                    "changetax",
                    "marketingfee",
                    "liquidityfee",
                )
            )
        )

    features.update(calculate_liquidity_features(dex_metrics))

    # Keep all model fields numeric and finite.
    for column in FEATURE_COLUMNS:
        value = _safe_float(features.get(column))
        features[column] = float(value) if value is not None else MISSING_SENTINEL

    return features


def extract_features_from_mock(mock_data: dict) -> dict:
    """Mock-mode adapter; preserves the current schema."""
    features = {column: MISSING_SENTINEL for column in FEATURE_COLUMNS}
    features.update({
        "address": mock_data.get("address", ""),
        "data_mode": "MOCK",
        "early_hours": float(mock_data.get("early_hours", EARLY_HOURS_DEFAULT)),
        "holder_balance_status": "mock",
    })
    for column in FEATURE_COLUMNS:
        value = _safe_float(mock_data.get(column))
        if value is not None:
            features[column] = value
    return features


def build_feature_vector(features: dict) -> list[float]:
    """Build a model vector in the exact FEATURE_COLUMNS order."""
    vector = []
    for column in FEATURE_COLUMNS:
        value = _safe_float(features.get(column))
        vector.append(float(value) if value is not None else MISSING_SENTINEL)
    return vector
