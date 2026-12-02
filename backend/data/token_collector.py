"""
backend/data/token_collector.py

Shared real-blockchain observation pipeline used identically by both
training dataset construction and live prediction.

Observation window anchor priority:
  1. First Uniswap V2 Mint event (when liquidity actually opens for trading)
  2. Fallback: first ERC-20 Transfer (preferring non-mint transfers)
  3. Fallback: contract deployment timestamp
"""

from __future__ import annotations

import time
from typing import Optional

from data import etherscan as eth_api
from data.dex_features import (
    ZERO_ADDRESS,
    calculate_uniswap_v2_liquidity_features,
    find_first_uniswap_v2_liquidity_event,
)
from features.feature_extractor import (
    EARLY_HOURS_DEFAULT,
    extract_features_from_etherscan,
)


class InsufficientObservationWindowError(ValueError):
    """Raised when a token has not completed the configured observation window."""


def _parse_block_timestamp(block: dict) -> int:
    value = block.get("timestamp")
    if value is None:
        raise ValueError("Cutoff block response has no timestamp")
    text = str(value)
    return int(text, 16) if text.startswith("0x") else int(text)


def _resolve_launch_anchor(
    address: str,
    deployment_timestamp: int,
    deployment_block: int,
) -> tuple[int, int, str]:
    """
    Determine the start of the active observation window.

    Returns (anchor_timestamp, anchor_block, anchor_type).
    """
    try:
        lp_event = find_first_uniswap_v2_liquidity_event(
            token_address=address,
            deployment_block=deployment_block,
        )
        if lp_event:
            anchor_ts = max(deployment_timestamp, int(lp_event["timestamp"]))
            anchor_blk = max(deployment_block, int(lp_event["block_number"]))
            return anchor_ts, anchor_blk, "uniswap_v2_mint"
    except Exception as exc:
        print(f"      [WARN] DEX anchor lookup failed for {address[:10]}...: {exc}")

    try:
        early_transfers = eth_api.get_first_token_transfers(
            address, start_block=deployment_block, limit=25
        )
        if early_transfers:
            non_mint = [
                tx for tx in early_transfers
                if str(tx.get("from", "")).lower() != ZERO_ADDRESS
            ]
            chosen = non_mint[0] if non_mint else early_transfers[0]
            ts_raw = chosen.get("timeStamp")
            blk_raw = chosen.get("blockNumber")
            if ts_raw is not None and blk_raw is not None:
                anchor_ts = max(deployment_timestamp, int(ts_raw))
                anchor_blk = max(deployment_block, int(blk_raw))
                return anchor_ts, anchor_blk, "first_transfer"
    except Exception as exc:
        print(f"      [WARN] Transfer anchor lookup failed for {address[:10]}...: {exc}")

    return deployment_timestamp, deployment_block, "deployment"


def collect_token_observation(
    address: str,
    early_hours: float = EARLY_HOURS_DEFAULT,
    verbose: bool = False,
) -> dict:
    """
    Fetch Etherscan + Uniswap V2 data for one token using the active-launch
    early window and return extracted features + metadata.
    """
    if early_hours <= 0:
        raise ValueError("early_hours must be greater than zero")

    creation = eth_api.get_contract_creation(address)
    if not creation:
        raise ValueError("Etherscan contract creation record not found")

    deployment_timestamp, deployment_block = eth_api.get_contract_deployment_info(
        creation
    )
    anchor_timestamp, anchor_block, anchor_type = _resolve_launch_anchor(
        address=address,
        deployment_timestamp=deployment_timestamp,
        deployment_block=deployment_block,
    )

    cutoff_timestamp = anchor_timestamp + int(early_hours * 3600)
    if cutoff_timestamp > int(time.time()):
        raise InsufficientObservationWindowError(
            f"This token has not completed its first {early_hours:g} hours "
            f"after {anchor_type}. Wait until the observation window finishes."
        )

    cutoff_block = eth_api.get_block_number_by_timestamp(cutoff_timestamp)
    if cutoff_block < anchor_block:
        cutoff_block = anchor_block

    cutoff_block_data = eth_api.get_block_by_number(cutoff_block)
    if not cutoff_block_data:
        raise ValueError("Could not retrieve observation cutoff block")
    analysis_timestamp = max(anchor_timestamp, _parse_block_timestamp(cutoff_block_data))

    # Fetch transfers from deployment_block so initial mints before LP launch
    # are included in net balance reconstruction without negative-balance gaps.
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
        deployer, start_block=anchor_block, end_block=cutoff_block
    )

    deployer_pre_txs: list[dict] = []
    if deployment_block > 0:
        try:
            deployer_pre_txs = eth_api.get_normal_transactions(
                deployer,
                start_block=0,
                end_block=deployment_block - 1,
                max_pages=3,
                raise_on_cap=False,
            )
        except Exception as exc:
            print(f"      [WARN] Pre-launch deployer lookup failed: {exc}")

    abi = eth_api.get_contract_abi(address)

    dex_metrics: Optional[dict] = None
    try:
        dex_metrics = calculate_uniswap_v2_liquidity_features(
            token_address=address,
            deployment_block=deployment_block,
            cutoff_block=cutoff_block,
            early_hours=early_hours,
            anchor_block=anchor_block,
        )
    except Exception as exc:
        print(f"      [WARN] DEX collection failed for {address}: {exc}")

    if verbose:
        print(
            f"      Anchor={anchor_type} | Blocks {anchor_block:,}–{cutoff_block:,} | "
            f"transfers={len(transfers):,} | deployer_pre={len(deployer_pre_txs):,}"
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
        anchor_timestamp=anchor_timestamp,
        anchor_type=anchor_type,
        deployer_pre_tx_count=len(deployer_pre_txs),
        dex_metrics=dex_metrics,
        lp_lock_records=None,
        total_lp_supply=None,
    )
    features["deployment_block"] = deployment_block
    features["anchor_block"] = anchor_block
    features["cutoff_block"] = cutoff_block
    features["transfer_count_page_boundary_warning"] = bool(
        len(transfers) and len(transfers) % 1000 == 0
    )
    features["deployer_count_page_boundary_warning"] = bool(
        len(deployer_txs) and len(deployer_txs) % 1000 == 0
    )
    return features
