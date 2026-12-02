"""
data/mock_data.py
-----------------
Deterministic mock blockchain data for use when no Etherscan API key is
present, or for fast unit testing without network calls.

!! THIS IS NOT REAL BLOCKCHAIN DATA !!
   All values are synthetic and approximate behavioural patterns
   observed in known rug-pull vs legitimate token literature.
   These are used ONLY to demonstrate the pipeline structure.
   Results produced from mock data MUST NOT be presented as real analysis.

The mock generator is seeded from the token address so the same address
always produces the same result (deterministic).
"""

import hashlib
import math
import random
import time
from typing import Optional


# ---------------------------------------------------------------------------
# Behavioural profiles
# ---------------------------------------------------------------------------

# These are approximate patterns — NOT ground truth.
# Rug-pull tokens tend to show high concentration + high velocity early.
# Legitimate tokens tend to show wider distribution + steadier growth.

_RUGPULL_PROFILE = {
    "num_transfers_range": (20, 400),
    "first_hour_frac_range": (0.55, 0.95),
    "num_holders_range": (10, 120),
    "num_senders_range": (3, 25),
    "concentration_range": (0.55, 0.95),
    "gini_range": (0.65, 0.97),
    "deployer_tx_count_range": (2, 20),
    "deployer_pre_tx_count_range": (0, 10),
    "launch_delay_hours_range": (0.01, 1.5),
    "verified_prob": 0.65,
    "mint_flag_prob": 0.45,
    "pause_flag_prob": 0.35,
    "blacklist_flag_prob": 0.50,
    "tax_modify_flag_prob": 0.60,
    "dex_pair_prob": 0.90,
    "lp_mint_range": (1, 3),
    "lp_burn_range": (1, 4),
    "removed_ratio_range": (0.40, 1.0),
}

_LEGIT_PROFILE = {
    "num_transfers_range": (300, 15_000),
    "first_hour_frac_range": (0.10, 0.45),
    "num_holders_range": (150, 10_000),
    "num_senders_range": (80, 5_000),
    "concentration_range": (0.02, 0.30),
    "gini_range": (0.30, 0.68),
    "deployer_tx_count_range": (5, 80),
    "deployer_pre_tx_count_range": (30, 1_500),
    "launch_delay_hours_range": (0.5, 48.0),
    "verified_prob": 0.95,
    "mint_flag_prob": 0.15,
    "pause_flag_prob": 0.10,
    "blacklist_flag_prob": 0.05,
    "tax_modify_flag_prob": 0.08,
    "dex_pair_prob": 0.90,
    "lp_mint_range": (2, 25),
    "lp_burn_range": (0, 2),
    "removed_ratio_range": (0.0, 0.08),
}


def _seed_from_address(address: str) -> int:
    """Derive a deterministic seed from the token address."""
    digest = hashlib.sha256(address.lower().encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _rand_float(rng: random.Random, lo: float, hi: float) -> float:
    return round(rng.uniform(lo, hi), 6)


def _rand_int(rng: random.Random, lo: int, hi: int) -> int:
    return rng.randint(lo, hi)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_mock_token_data(
    address: str,
    label: Optional[int] = None,
    early_hours: float = 6.0,
) -> dict:
    """
    Generate synthetic on-chain statistics for a token address.

    Parameters
    ----------
    address     : token contract address (used as RNG seed)
    label       : 1 = rug pull, 0 = legitimate, None = guess from address hash
    early_hours : early-detection window in hours (unused here but recorded)

    Returns
    -------
    dict with raw-style blockchain statistics (same keys as real Etherscan output
    processed by the feature extractor).

    DATA MODE: MOCK — all values are synthetic.
    """
    seed = _seed_from_address(address)
    rng = random.Random(seed)

    if label is None:
        # Guess: if first nibble of hash >= 8, treat as rug pull
        label = 1 if (seed >> 60) >= 8 else 0

    profile = _RUGPULL_PROFILE if label == 1 else _LEGIT_PROFILE

    num_transfers = _rand_int(rng, *profile["num_transfers_range"])
    early_frac    = _rand_float(rng, *profile["first_hour_frac_range"])
    first_hour    = int(round(num_transfers * early_frac))
    num_holders   = _rand_int(rng, *profile["num_holders_range"])
    num_senders   = _rand_int(rng, *profile["num_senders_range"])

    concentration = _rand_float(rng, *profile["concentration_range"])
    gini          = _rand_float(rng, *profile["gini_range"])
    deployer_txs  = _rand_int(rng, *profile["deployer_tx_count_range"])
    pre_txs       = _rand_int(rng, *profile["deployer_pre_tx_count_range"])
    launch_delay  = _rand_float(rng, *profile["launch_delay_hours_range"])

    verified = int(rng.random() < profile["verified_prob"])
    if verified:
        mint_flag       = int(rng.random() < profile["mint_flag_prob"])
        pause_flag      = int(rng.random() < profile["pause_flag_prob"])
        blacklist_flag  = int(rng.random() < profile["blacklist_flag_prob"])
        tax_modify_flag = int(rng.random() < profile["tax_modify_flag_prob"])
    else:
        mint_flag = pause_flag = blacklist_flag = tax_modify_flag = -1

    dex_found = int(rng.random() < profile["dex_pair_prob"])
    if dex_found:
        lp_mints = _rand_int(rng, *profile["lp_mint_range"])
        lp_burns = _rand_int(rng, *profile["lp_burn_range"])
        removed_ratio = _rand_float(rng, *profile["removed_ratio_range"]) if lp_burns > 0 else 0.0
        retained_ratio = round(max(0.0, 1.0 - removed_ratio), 6)
        removal_velocity = round(removed_ratio * 100.0 / max(early_hours, 1e-6), 6)
    else:
        lp_mints = lp_burns = -1
        removed_ratio = retained_ratio = removal_velocity = -1.0

    return {
        "address":                      address,
        "data_mode":                    "MOCK",
        "label_hint":                   label,
        "early_hours":                  early_hours,
        "num_transfers":                num_transfers,
        "transfers_first_hour":         first_hour,
        "early_transfer_ratio":         round(early_frac, 6),
        "num_unique_holders":           num_holders,
        "num_unique_senders":           num_senders,
        "holder_concentration":         concentration,
        "gini_coefficient":             gini,
        "deployer_tx_count":            deployer_txs,
        "deployer_pre_tx_count":        pre_txs,
        "deploy_to_launch_delay_hours": launch_delay,
        "is_contract_verified":         verified,
        "mint_flag":                    mint_flag,
        "pause_flag":                   pause_flag,
        "blacklist_flag":               blacklist_flag,
        "tax_modify_flag":              tax_modify_flag,
        "dex_pair_found":               dex_found,
        "lp_mint_count":                lp_mints,
        "lp_burn_count":                lp_burns,
        "net_liquidity_retained_ratio": retained_ratio,
        "liquidity_removed_ratio":      removed_ratio,
        "liquidity_removal_velocity":   removal_velocity,
    }
