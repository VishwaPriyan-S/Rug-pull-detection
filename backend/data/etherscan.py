"""
backend/data/etherscan.py

Etherscan API V2 wrapper for Ethereum mainnet.

Includes:
- ERC-20 transfer pagination
- Normal transaction pagination
- Contract creation lookup
- Deployment transaction/block timestamp lookup
- Block lookup by number and timestamp
- Event log pagination
- Historical eth_call

This module does not download the full Ethereum blockchain. Callers should
supply the narrow block range they need (for this project: the first six
hours after deployment).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv


_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
if _ENV_FILE.exists():
    load_dotenv(dotenv_path=_ENV_FILE)
else:
    load_dotenv()

ETHERSCAN_BASE_URL = "https://api.etherscan.io/v2/api"
CHAIN_ID = "1"                         # Ethereum mainnet
REQUEST_DELAY_SECONDS = 0.25
ACCOUNT_PAGE_SIZE = 1_000
LOG_PAGE_SIZE = 1_000
DEFAULT_MAX_PAGES = 100


def _get_api_key() -> Optional[str]:
    return os.environ.get("ETHERSCAN_API_KEY") or None


def data_mode() -> str:
    return "REAL_BLOCKCHAIN" if _get_api_key() else "MOCK"


def _call(params: dict, retries: int = 3) -> dict:
    """
    Execute one Etherscan V2 request.

    The caller's dictionary is copied so adding apikey/chainid does not mutate
    a dictionary that may be reused for another page.
    """
    api_key = _get_api_key()
    if not api_key:
        raise ValueError(
            "ETHERSCAN_API_KEY is not configured. "
            "Set it in backend/.env before requesting real blockchain data."
        )

    request_params = dict(params)
    request_params["apikey"] = api_key
    request_params.setdefault("chainid", CHAIN_ID)

    last_error = None

    for attempt in range(max(1, retries)):
        time.sleep(REQUEST_DELAY_SECONDS)

        try:
            response = requests.get(
                ETHERSCAN_BASE_URL,
                params=request_params,
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as exc:
            last_error = f"Etherscan HTTP/network error: {exc}"
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise ValueError(last_error) from exc
        except ValueError as exc:
            # Includes invalid JSON responses.
            last_error = f"Invalid Etherscan response: {exc}"
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise ValueError(last_error) from exc

        status = str(data.get("status", "1"))
        message = str(data.get("message", ""))
        result = data.get("result")
        result_text = str(result) if result is not None else ""
        combined = f"{message} {result_text}".lower()

        if status == "0":
            rate_limited = (
                "rate limit" in combined
                or "max rate limit" in combined
                or "too many requests" in combined
            )
            if rate_limited:
                if attempt + 1 < retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise ValueError(
                    "Etherscan rate limit reached. Wait before retrying."
                )

            empty_phrases = (
                "no data found",
                "no records found",
                "no transactions found",
                "no records",
                "no transactions",
                "resource does not exist",
                "contract source code not verified",
            )
            if any(phrase in combined for phrase in empty_phrases):
                return {
                    "status": "1",
                    "message": "OK",
                    "result": [] if isinstance(result, list) or result is None else "",
                }

            raise ValueError(
                f"Etherscan API error: {message} — {result_text}"
            )

        # Proxy calls may return an error object inside result while status=1.
        if isinstance(result, dict) and result.get("error"):
            err = result["error"]
            raise ValueError(f"Etherscan proxy error: {err}")

        return data

    raise ValueError(last_error or "Etherscan request failed")


def _row_identity(row: dict) -> tuple:
    tx_hash = str(row.get("hash") or row.get("transactionHash") or "").lower()
    log_index = str(row.get("logIndex") or "")
    if tx_hash and log_index:
        return tx_hash, log_index
    if tx_hash:
        return (tx_hash,)
    return tuple(sorted((str(k), str(v)) for k, v in row.items()))


def _paginate_list_action(
    base_params: dict,
    page_size: int,
    max_pages: int = DEFAULT_MAX_PAGES,
    raise_on_cap: bool = True,
) -> list[dict]:
    """
    Retrieve pages using a 1,000-row page size, which is compatible with
    common Etherscan plan limits. If a page is full, continue to the next page.
    Duplicate records are removed. If an API repeats a full page, stop with
    an explicit error rather than silently treating the data as complete.
    """
    if page_size <= 0:
        raise ValueError("page_size must be positive")

    all_rows: list[dict] = []
    seen = set()

    for page in range(1, max_pages + 1):
        params = dict(base_params)
        params["page"] = page
        params["offset"] = page_size
        response = _call(params)
        rows = response.get("result", [])

        if not isinstance(rows, list):
            if not rows:
                break
            raise ValueError(
                f"Expected a list from Etherscan, received {type(rows).__name__}"
            )
        if not rows:
            break

        new_rows = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            key = _row_identity(row)
            if key not in seen:
                seen.add(key)
                new_rows.append(row)

        if not new_rows and len(rows) >= page_size:
            raise ValueError(
                "Etherscan returned a repeated full page during pagination. "
                "The result may be capped or page parameters may be ignored."
            )

        all_rows.extend(new_rows)

        if len(rows) < page_size:
            break
    else:
        if raise_on_cap:
            raise ValueError(
                f"Pagination reached {max_pages} pages. Narrow the block range "
                "or increase the safety limit; data may be incomplete."
            )

    return all_rows


def get_first_token_transfers(
    token_address: str,
    start_block: int = 0,
    limit: int = 25,
) -> list[dict]:
    """Fetch only the earliest ERC-20 transfers for launch-anchor fallback."""
    if not token_address or not token_address.startswith("0x"):
        raise ValueError("A valid token contract address is required")
    response = _call({
        "module": "account",
        "action": "tokentx",
        "contractaddress": token_address,
        "startblock": int(start_block),
        "endblock": 99_999_999,
        "page": 1,
        "offset": max(1, min(int(limit), ACCOUNT_PAGE_SIZE)),
        "sort": "asc",
    })
    rows = response.get("result", [])
    return rows if isinstance(rows, list) else []


def get_token_transfers(
    token_address: str,
    start_block: int = 0,
    end_block: int = 99_999_999,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> list[dict]:
    """Fetch ERC-20 Transfer records in ascending block order."""
    if not token_address or not token_address.startswith("0x"):
        raise ValueError("A valid token contract address is required")

    params = {
        "module": "account",
        "action": "tokentx",
        "contractaddress": token_address,
        "startblock": int(start_block),
        "endblock": int(end_block),
        "sort": "asc",
    }
    return _paginate_list_action(
        params,
        page_size=ACCOUNT_PAGE_SIZE,
        max_pages=max_pages,
    )


def get_normal_transactions(
    address: Optional[str],
    start_block: int = 0,
    end_block: int = 99_999_999,
    max_pages: int = DEFAULT_MAX_PAGES,
    raise_on_cap: bool = True,
) -> list[dict]:
    """Fetch normal ETH transactions for an address in ascending order."""
    if not address or not isinstance(address, str) or not address.startswith("0x"):
        return []

    params = {
        "module": "account",
        "action": "txlist",
        "address": address,
        "startblock": int(start_block),
        "endblock": int(end_block),
        "sort": "asc",
    }
    return _paginate_list_action(
        params,
        page_size=ACCOUNT_PAGE_SIZE,
        max_pages=max_pages,
        raise_on_cap=raise_on_cap,
    )


def get_contract_creation(token_address: str) -> Optional[dict]:
    """Return Etherscan's contract-creation record for one contract."""
    data = _call({
        "module": "contract",
        "action": "getcontractcreation",
        "contractaddresses": token_address,
    })
    result = data.get("result", [])
    if isinstance(result, list) and result:
        return result[0]
    return None


def get_contract_abi(token_address: str) -> Optional[list]:
    """Return a verified contract ABI, or None when it is unavailable."""
    try:
        data = _call({
            "module": "contract",
            "action": "getabi",
            "address": token_address,
        })
        value = data.get("result", "")
        if isinstance(value, list):
            return value
        if isinstance(value, str) and value.startswith("["):
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else None
    except Exception as exc:
        print(f"  [WARN] ABI unavailable for {token_address[:10]}...: {exc}")
    return None


def get_block_by_number(block_number: int) -> Optional[dict]:
    """Fetch an Ethereum block by number through the Etherscan proxy API."""
    data = _call({
        "module": "proxy",
        "action": "eth_getBlockByNumber",
        "tag": hex(int(block_number)),
        "boolean": "false",
    })
    result = data.get("result")
    return result if isinstance(result, dict) else None


def get_block_number_by_timestamp(timestamp: int) -> int:
    """Return the block closest to, but not after, a Unix timestamp."""
    data = _call({
        "module": "block",
        "action": "getblocknobytime",
        "timestamp": int(timestamp),
        "closest": "before",
    })
    value = data.get("result")
    if value is None:
        raise ValueError(f"No block returned for timestamp {timestamp}")
    value = str(value)
    return int(value, 16) if value.startswith("0x") else int(value)


def get_contract_deployment_info(creation: dict) -> tuple[int, int]:
    """
    Return (deployment_timestamp, deployment_block).

    The creation endpoint normally provides txHash. The transaction's block
    is retrieved through the proxy API, then its timestamp is read from the
    containing block. A timestamp from an unverified/ambiguous source is not
    fabricated.
    """
    if not isinstance(creation, dict):
        raise ValueError("Contract creation record is missing")

    tx_hash = (
        creation.get("txHash")
        or creation.get("txhash")
        or creation.get("transactionHash")
    )

    if tx_hash:
        tx_data = _call({
            "module": "proxy",
            "action": "eth_getTransactionByHash",
            "txhash": tx_hash,
        })
        tx = tx_data.get("result")
        if isinstance(tx, dict) and tx.get("blockNumber"):
            raw_block = str(tx["blockNumber"])
            block_number = (
                int(raw_block, 16) if raw_block.startswith("0x") else int(raw_block)
            )
            block = get_block_by_number(block_number)
            if block and block.get("timestamp"):
                raw_timestamp = str(block["timestamp"])
                timestamp = (
                    int(raw_timestamp, 16)
                    if raw_timestamp.startswith("0x")
                    else int(raw_timestamp)
                )
                return timestamp, block_number

    # Some account/contract API responses include both fields. Verify the
    # timestamp against the corresponding block when possible.
    raw_block = creation.get("blockNumber") or creation.get("blocknumber")
    raw_timestamp = creation.get("timeStamp") or creation.get("timestamp")

    if raw_block is not None:
        block_number = int(raw_block, 16) if str(raw_block).startswith("0x") else int(raw_block)
        block = get_block_by_number(block_number)
        if block and block.get("timestamp"):
            ts = str(block["timestamp"])
            return (
                int(ts, 16) if ts.startswith("0x") else int(ts),
                block_number,
            )

    if raw_timestamp is not None and raw_block is not None:
        block_number = int(raw_block, 16) if str(raw_block).startswith("0x") else int(raw_block)
        return int(raw_timestamp), block_number

    raise ValueError(
        "Could not verify contract deployment timestamp. "
        "The creation transaction or its block timestamp was unavailable."
    )


def get_logs(
    address: str,
    from_block: int,
    to_block: int,
    topic0: str,
    topic1: str | None = None,
    topic2: str | None = None,
    max_pages: int = DEFAULT_MAX_PAGES,
    raise_on_cap: bool = True,
) -> list[dict]:
    """
    Fetch contract logs with pagination.

    Keep block ranges narrow or filter by indexed topics.
    """
    if int(to_block) < int(from_block):
        return []

    params = {
        "module": "logs",
        "action": "getLogs",
        "fromBlock": int(from_block),
        "toBlock": int(to_block),
        "address": address,
        "topic0": topic0,
    }
    if topic1:
        params["topic1"] = topic1
    if topic2:
        params["topic2"] = topic2

    return _paginate_list_action(
        params,
        page_size=LOG_PAGE_SIZE,
        max_pages=max_pages,
        raise_on_cap=raise_on_cap,
    )


def eth_call(to_address: str, call_data: str, block_number: int) -> str:
    """Execute a read-only contract call at a historical block."""
    data = _call({
        "module": "proxy",
        "action": "eth_call",
        "to": to_address,
        "data": call_data,
        "tag": hex(int(block_number)),
    })
    result = data.get("result")
    if not isinstance(result, str) or result in ("", "0x"):
        raise ValueError(
            f"Historical eth_call returned no data for {to_address} "
            f"at block {block_number}"
        )
    return result
