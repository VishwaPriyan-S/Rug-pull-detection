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
    "num_transfers_range": (50, 800),
    "num_holders_range": (20, 150),
    "num_senders_range": (5, 30),           # few deployer-side wallets
    "concentration_range": (0.55, 0.95),    # top holder controls most supply
    "gini_range": (0.70, 0.97),
    "deployer_tx_count_range": (1, 15),     # fresh deployer wallet
    "avg_tx_value_eth_range": (0.01, 2.0),
    "contract_age_days_range": (0.0, 30.0),
    "mint_flag_prob": 0.60,
    "pause_flag_prob": 0.40,
}

_LEGIT_PROFILE = {
    "num_transfers_range": (500, 50_000),
    "num_holders_range": (200, 50_000),
    "num_senders_range": (100, 20_000),
    "concentration_range": (0.02, 0.25),    # distributed supply
    "gini_range": (0.30, 0.65),
    "deployer_tx_count_range": (50, 2000),  # experienced deployer
    "avg_tx_value_eth_range": (0.5, 20.0),
    "contract_age_days_range": (100.0, 2000.0),
    "mint_flag_prob": 0.10,
    "pause_flag_prob": 0.05,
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
    num_holders   = _rand_int(rng, *profile["num_holders_range"])
    num_senders   = _rand_int(rng, *profile["num_senders_range"])

    concentration = _rand_float(rng, *profile["concentration_range"])
    gini          = _rand_float(rng, *profile["gini_range"])
    deployer_txs  = _rand_int(rng, *profile["deployer_tx_count_range"])
    avg_val       = _rand_float(rng, *profile["avg_tx_value_eth_range"])
    age_days      = _rand_float(rng, *profile["contract_age_days_range"])

    mint_flag  = int(rng.random() < profile["mint_flag_prob"])
    pause_flag = int(rng.random() < profile["pause_flag_prob"])

    return {
        "address":              address,
        "data_mode":            "MOCK",
        "label_hint":           label,
        "early_hours":          early_hours,
        # --- raw stats ---
        "num_transfers":        num_transfers,
        "num_unique_holders":   num_holders,
        "num_unique_senders":   num_senders,
        "holder_concentration": concentration,
        "gini_coefficient":     gini,
        "deployer_tx_count":    deployer_txs,
        "avg_tx_value_eth":     avg_val,
        "contract_age_days":    age_days,
        "mint_flag":            mint_flag,
        "pause_flag":           pause_flag,
        # --- stubs for future DEX features ---
        "lp_lock_status":               -1,   # requires TheGraph / DEX data
        "liquidity_removal_velocity":   -1,   # requires LP event data
    }
