"""
backend/data/dex_features.py

Uniswap V2 early-liquidity feature collection for Ethereum mainnet.

Important semantics:
- dex_pair_found = 1: at least one Uniswap V2 pair was found in the window.
- dex_pair_found = 0: factory was active and queried successfully, but no
  pair was created in this token's observation window.
- dex_pair_found = -1: this observation is not possible/reliable (for example,
  the Uniswap V2 factory had not yet been deployed).
- A missing Uniswap V2 pair does NOT mean no liquidity exists on other DEXs.
- Liquidity figures are token-side event amounts, not USD liquidity.
"""

from __future__ import annotations

from data import etherscan as eth_api

UNISWAP_V2_FACTORY = "0x5c69bee701ef814a2b6a3edd4b1652cb9cc5aa6f"
# Uniswap V2 factory deployment block on Ethereum mainnet.
UNISWAP_V2_FACTORY_DEPLOYMENT_BLOCK = 10_000_835

PAIR_CREATED_TOPIC = (
    "0x0d3648bd0f6ba80134a33ba9275ac585"
    "d9d315f0ad8355cddefde31afa28d0e9"
)
MINT_TOPIC = (
    "0x4c209b5fc8ad50758f13e2e1088ba56a"
    "560dff690a1c6fef26394f4c03821c4f"
)
BURN_TOPIC = (
    "0xdccd412f0b1252819cb1fd330b93224"
    "ca42612892bb3f4f789976e6d81936496"
)
TOKEN0_SELECTOR = "0x0dfe1681"
TOKEN1_SELECTOR = "0xd21220a7"
DECIMALS_SELECTOR = "0x313ce567"
MISSING = -1.0
ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"


def _topic_address(address: str) -> str:
    clean = str(address).lower().removeprefix("0x")
    if len(clean) != 40:
        raise ValueError(f"Invalid Ethereum address: {address}")
    return "0x" + clean.zfill(64)


def _decode_address(word: str) -> str:
    clean = str(word).removeprefix("0x")
    if len(clean) < 40:
        raise ValueError("ABI address data is too short")
    return "0x" + clean[-40:].lower()


def _decode_uint(word: str) -> int:
    clean = str(word).removeprefix("0x")
    if not clean:
        raise ValueError("Empty ABI uint data")
    return int(clean, 16)


def _eth_call_address(address: str, selector: str, block_number: int) -> str:
    return _decode_address(eth_api.eth_call(address, selector, block_number))


def _get_pair_tokens(pair_address: str, block_number: int) -> tuple[str, str]:
    return (
        _eth_call_address(pair_address, TOKEN0_SELECTOR, block_number),
        _eth_call_address(pair_address, TOKEN1_SELECTOR, block_number),
    )


def _get_token_decimals(token_address: str, block_number: int) -> int:
    decimals = _decode_uint(
        eth_api.eth_call(token_address, DECIMALS_SELECTOR, block_number)
    )
    if decimals < 0 or decimals > 36:
        raise ValueError(f"Invalid ERC-20 decimals: {decimals}")
    return decimals


def find_uniswap_v2_pairs(
    token_address: str,
    deployment_block: int,
    cutoff_block: int,
) -> list[str]:
    if cutoff_block < deployment_block:
        return []
    topic = _topic_address(token_address)
    logs0 = eth_api.get_logs(
        address=UNISWAP_V2_FACTORY,
        from_block=deployment_block,
        to_block=cutoff_block,
        topic0=PAIR_CREATED_TOPIC,
        topic1=topic,
    )
    logs1 = eth_api.get_logs(
        address=UNISWAP_V2_FACTORY,
        from_block=deployment_block,
        to_block=cutoff_block,
        topic0=PAIR_CREATED_TOPIC,
        topic2=topic,
    )
    pairs = set()
    for log in (logs0 or []) + (logs1 or []):
        data = str(log.get("data", "0x")).removeprefix("0x")
        # PairCreated data: pair address (word 0), pair length (word 1).
        if len(data) < 128:
            continue
        pair = _decode_address(data[:64])
        if pair != ZERO_ADDRESS:
            pairs.add(pair)
    return sorted(pairs)


def _get_pair_mint_burn_logs(
    pair_address: str,
    deployment_block: int,
    cutoff_block: int,
) -> tuple[list[dict], list[dict]]:
    mint_logs = eth_api.get_logs(
        address=pair_address,
        from_block=deployment_block,
        to_block=cutoff_block,
        topic0=MINT_TOPIC,
    )
    burn_logs = eth_api.get_logs(
        address=pair_address,
        from_block=deployment_block,
        to_block=cutoff_block,
        topic0=BURN_TOPIC,
    )
    return mint_logs or [], burn_logs or []


def _sum_token_side_amount(logs: list[dict], token_is_token0: bool) -> int:
    total = 0
    for log in logs:
        data = str(log.get("data", "0x")).removeprefix("0x")
        if len(data) < 128:
            continue
        try:
            amount0 = _decode_uint(data[:64])
            amount1 = _decode_uint(data[64:128])
        except ValueError:
            continue
        total += amount0 if token_is_token0 else amount1
    return total


def calculate_uniswap_v2_liquidity_features(
    token_address: str,
    deployment_block: int,
    cutoff_block: int,
    early_hours: float,
) -> dict:
    result = {
        "uniswap_v2_pair_count": 0,
        "dex_pair_found": MISSING,
        "liquidity_added_token": MISSING,
        "liquidity_removed_token": MISSING,
        "liquidity_removed_ratio": MISSING,
        "liquidity_removal_velocity": MISSING,
        "dex_data_status": "unavailable",
    }
    if early_hours <= 0:
        raise ValueError("early_hours must be greater than zero")
    if cutoff_block < deployment_block:
        raise ValueError("cutoff_block precedes deployment_block")

    if cutoff_block < UNISWAP_V2_FACTORY_DEPLOYMENT_BLOCK:
        result["dex_data_status"] = "factory_not_deployed_yet"
        return result

    query_start = max(int(deployment_block), UNISWAP_V2_FACTORY_DEPLOYMENT_BLOCK)
    pairs = find_uniswap_v2_pairs(token_address, query_start, int(cutoff_block))
    result["uniswap_v2_pair_count"] = len(pairs)
    result["dex_pair_found"] = 1.0 if pairs else 0.0

    if not pairs:
        result["dex_data_status"] = "no_uniswap_v2_pair_in_window"
        return result

    try:
        decimals = _get_token_decimals(token_address, int(cutoff_block))
    except Exception as exc:
        result["dex_data_status"] = f"token_decimals_lookup_failed: {exc}"
        result["dex_pair_found"] = 1.0
        return result

    added_raw = 0
    removed_raw = 0
    valid_pair_count = 0

    for pair in pairs:
        try:
            token0, token1 = _get_pair_tokens(pair, int(cutoff_block))
            if token0.lower() == token_address.lower():
                is_token0 = True
            elif token1.lower() == token_address.lower():
                is_token0 = False
            else:
                continue

            mint_logs, burn_logs = _get_pair_mint_burn_logs(
                pair, int(deployment_block), int(cutoff_block)
            )
            added_raw += _sum_token_side_amount(mint_logs, is_token0)
            removed_raw += _sum_token_side_amount(burn_logs, is_token0)
            valid_pair_count += 1
        except Exception as exc:
            print(f"      [WARN] Pair inspection failed for {pair}: {exc}")

    if valid_pair_count == 0:
        result["dex_data_status"] = "pair_inspection_failed"
        return result

    divisor = 10 ** decimals
    added = added_raw / divisor
    removed = removed_raw / divisor
    result["liquidity_added_token"] = float(added)
    result["liquidity_removed_token"] = float(removed)

    if added_raw <= 0:
        result["dex_data_status"] = "pair_found_but_no_mint_event"
        return result

    removed_ratio = removed_raw / added_raw
    result["liquidity_removed_ratio"] = float(removed_ratio)
    result["liquidity_removal_velocity"] = float(
        removed_ratio * 100.0 / float(early_hours)
    )
    result["dex_data_status"] = "ok"
    return result
