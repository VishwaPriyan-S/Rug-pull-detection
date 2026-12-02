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

# Major quote assets prioritized when selecting the primary LP launch anchor.
PREFERRED_QUOTE_TOKENS = {
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",  # WETH
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",  # USDC
    "0xdac17f958d2ee523a2206206994597c13d831ec7",  # USDT
    "0x6b175474e89094c44da98b954eedeac495271d0f",  # DAI
}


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


def _parse_hex_or_int(value) -> int | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw or raw == "0x":
        return None
    return int(raw, 16) if raw.startswith("0x") else int(raw)


def _log_block_and_timestamp(log: dict) -> tuple[int, int] | None:
    block_num = _parse_hex_or_int(log.get("blockNumber"))
    if block_num is None:
        return None
    ts = _parse_hex_or_int(log.get("timeStamp"))
    if ts is None:
        block = eth_api.get_block_by_number(block_num)
        if block:
            ts = _parse_hex_or_int(block.get("timestamp"))
    if ts is None:
        return None
    return block_num, ts


def find_uniswap_v2_pair_records(
    token_address: str,
    from_block: int,
    to_block: int,
) -> list[dict]:
    """Return Uniswap V2 PairCreated records with pair address, quote token, and block."""
    if to_block < from_block:
        return []
    query_start = max(int(from_block), UNISWAP_V2_FACTORY_DEPLOYMENT_BLOCK)
    if to_block < query_start:
        return []

    topic = _topic_address(token_address)
    target = token_address.lower()
    logs0 = eth_api.get_logs(
        address=UNISWAP_V2_FACTORY,
        from_block=query_start,
        to_block=to_block,
        topic0=PAIR_CREATED_TOPIC,
        topic1=topic,
    )
    logs1 = eth_api.get_logs(
        address=UNISWAP_V2_FACTORY,
        from_block=query_start,
        to_block=to_block,
        topic0=PAIR_CREATED_TOPIC,
        topic2=topic,
    )

    records_by_pair: dict[str, dict] = {}
    for log in (logs0 or []) + (logs1 or []):
        data = str(log.get("data", "0x")).removeprefix("0x")
        if len(data) < 128:
            continue
        pair = _decode_address(data[:64])
        if pair == ZERO_ADDRESS or pair in records_by_pair:
            continue

        topics = log.get("topics") or []
        quote_token = ""
        if len(topics) >= 3:
            t0 = _decode_address(topics[1])
            t1 = _decode_address(topics[2])
            quote_token = t1 if t0 == target else t0

        created_block = _parse_hex_or_int(log.get("blockNumber")) or query_start
        records_by_pair[pair] = {
            "pair": pair,
            "quote_token": quote_token,
            "created_block": created_block,
            "preferred_quote": quote_token in PREFERRED_QUOTE_TOKENS,
        }

    return sorted(
        records_by_pair.values(),
        key=lambda r: (not r["preferred_quote"], r["created_block"], r["pair"]),
    )


def find_uniswap_v2_pairs(
    token_address: str,
    deployment_block: int,
    cutoff_block: int,
) -> list[str]:
    return [
        rec["pair"]
        for rec in find_uniswap_v2_pair_records(
            token_address, deployment_block, cutoff_block
        )
    ]


def find_first_uniswap_v2_liquidity_event(
    token_address: str,
    deployment_block: int,
    search_end_block: int = 99_999_999,
) -> dict | None:
    """
    Locate the earliest Uniswap V2 Mint event for a token.

    Prioritizes pairs quoted in WETH/USDC/USDT/DAI when multiple pairs exist
    to avoid dust griefing pairs. Returns dict with timestamp, block_number,
    pair, and quote_token, or None if no Uniswap V2 Mint event exists.
    """
    if search_end_block < UNISWAP_V2_FACTORY_DEPLOYMENT_BLOCK:
        return None

    records = find_uniswap_v2_pair_records(
        token_address, deployment_block, search_end_block
    )
    if not records:
        return None

    preferred = [r for r in records if r["preferred_quote"]]
    candidates = preferred if preferred else records

    earliest: dict | None = None
    for rec in candidates:
        mint_logs = eth_api.get_logs(
            address=rec["pair"],
            from_block=max(int(deployment_block), int(rec["created_block"])),
            to_block=int(search_end_block),
            topic0=MINT_TOPIC,
            max_pages=1,
            raise_on_cap=False,
        )
        if not mint_logs:
            continue
        parsed = _log_block_and_timestamp(mint_logs[0])
        if not parsed:
            continue
        block_num, ts = parsed
        if earliest is None or (block_num, ts) < (
            earliest["block_number"],
            earliest["timestamp"],
        ):
            earliest = {
                "timestamp": ts,
                "block_number": block_num,
                "pair": rec["pair"],
                "quote_token": rec["quote_token"],
            }

    return earliest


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
    anchor_block: int | None = None,
) -> dict:
    result = {
        "uniswap_v2_pair_count": 0,
        "dex_pair_found": MISSING,
        "lp_mint_count": 0,
        "lp_burn_count": 0,
        "liquidity_added_token": MISSING,
        "liquidity_removed_token": MISSING,
        "liquidity_removed_ratio": MISSING,
        "net_liquidity_retained_ratio": MISSING,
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

    # Ratios do not depend on token decimals; fall back to 18 only for display amounts.
    try:
        decimals = _get_token_decimals(token_address, int(cutoff_block))
    except Exception:
        decimals = 18

    added_raw = 0
    removed_raw = 0
    mint_count = 0
    burn_count = 0
    valid_pair_count = 0
    event_start = max(query_start, int(anchor_block)) if anchor_block else query_start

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
                pair, event_start, int(cutoff_block)
            )
            mint_count += len(mint_logs)
            burn_count += len(burn_logs)
            added_raw += _sum_token_side_amount(mint_logs, is_token0)
            removed_raw += _sum_token_side_amount(burn_logs, is_token0)
            valid_pair_count += 1
        except Exception as exc:
            print(f"      [WARN] Pair inspection failed for {pair}: {exc}")

    result["lp_mint_count"] = mint_count
    result["lp_burn_count"] = burn_count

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
    result["net_liquidity_retained_ratio"] = float(max(0.0, 1.0 - removed_ratio))
    result["liquidity_removal_velocity"] = float(
        removed_ratio * 100.0 / float(early_hours)
    )
    result["dex_data_status"] = "ok"
    return result
