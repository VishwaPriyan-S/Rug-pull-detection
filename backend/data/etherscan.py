"""
data/etherscan.py
-----------------
Etherscan API wrapper for the rug-pull detection project.

DATA MODE:
  REAL_BLOCKCHAIN  — when ETHERSCAN_API_KEY is set in environment
  MOCK             — when no API key is present (deterministic fake data)

Only fetches data relevant to a single token contract. Does NOT download
the entire Ethereum blockchain.
"""

import os
import time
import requests
from typing import Optional
from pathlib import Path
from dotenv import load_dotenv

_env_file = Path(__file__).resolve().parent.parent / ".env"
if _env_file.exists():
    load_dotenv(dotenv_path=_env_file)
else:
    load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ETHERSCAN_BASE_URL = "https://api.etherscan.io/v2/api"
REQUEST_DELAY_SECONDS = 0.25          # stay within free-tier rate limit (5 req/s)
MAX_RECORDS_PER_CALL = 10_000         # Etherscan page cap


def _get_api_key() -> Optional[str]:
    """Return the Etherscan API key from the environment, or None."""
    return os.environ.get("ETHERSCAN_API_KEY") or None


def _call(params: dict) -> dict:
    """
    Make one Etherscan API call using the V2 endpoint.

    Raises ValueError on fatal API-level errors (e.g. invalid key, persistent rate limit).
    Returns empty structures when no data is found for the given address/query.
    """
    api_key = _get_api_key()
    if api_key:
        params["apikey"] = api_key

    # Etherscan V2 requires chainid (1 for Ethereum Mainnet)
    params.setdefault("chainid", "1")

    for attempt in range(3):
        time.sleep(REQUEST_DELAY_SECONDS)
        try:
            response = requests.get(ETHERSCAN_BASE_URL, params=params, timeout=20)
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as exc:
            raise ValueError(f"Etherscan HTTP error: {exc}") from exc

        status = str(data.get("status", "1"))
        message = str(data.get("message", ""))
        result = data.get("result")
        result_str = str(result) if result is not None else ""

        if status == "0":
            # Check for rate limiting
            if "rate limit" in result_str.lower() or "rate limit" in message.lower():
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise ValueError("Etherscan API rate limit reached. Please wait or retry.")

            # Empty data responses are normal for unverified contracts or tokens with no txs
            empty_indicators = (
                "no data found",
                "no records found",
                "no transactions found",
                "resource does not exist",
                "contract source code not verified",
            )
            msg_lower = message.lower()
            res_lower = result_str.lower()

            if any(ind in msg_lower or ind in res_lower for ind in empty_indicators) or result is None:
                return {"status": "1", "message": "OK", "result": [] if isinstance(result, list) or result is None else ""}

            raise ValueError(f"Etherscan API error: {message} — {result_str}")

        return data

    return {"status": "1", "message": "OK", "result": []}


# ---------------------------------------------------------------------------
# Public API functions
# ---------------------------------------------------------------------------

def get_token_transfers(token_address: str, start_block: int = 0) -> list[dict]:
    """
    Fetch ERC-20 Transfer events for a given token address.
    Returns a list of transfer dicts (Etherscan tokentx format).

    REAL_BLOCKCHAIN data: returns actual on-chain transfer records.
    """
    params = {
        "module": "account",
        "action": "tokentx",
        "contractaddress": token_address,
        "startblock": start_block,
        "endblock": 99_999_999,
        "sort": "asc",
        "offset": MAX_RECORDS_PER_CALL,
        "page": 1,
    }
    data = _call(params)
    res = data.get("result", [])
    return res if isinstance(res, list) else []


def get_normal_transactions(address: Optional[str], start_block: int = 0) -> list[dict]:
    """
    Fetch normal (ETH) transactions for a wallet or contract address.
    Used to inspect deployer wallet history.

    REAL_BLOCKCHAIN data.
    """
    if not address or not isinstance(address, str) or not address.startswith("0x"):
        return []
    params = {
        "module": "account",
        "action": "txlist",
        "address": address,
        "startblock": start_block,
        "endblock": 99_999_999,
        "sort": "asc",
        "offset": MAX_RECORDS_PER_CALL,
        "page": 1,
    }
    data = _call(params)
    res = data.get("result", [])
    return res if isinstance(res, list) else []


def get_contract_creation(token_address: str) -> Optional[dict]:
    """
    Return the contract creation transaction for a token.
    Provides: deployer address, creation timestamp, creation block.

    REAL_BLOCKCHAIN data.
    """
    params = {
        "module": "contract",
        "action": "getcontractcreation",
        "contractaddresses": token_address,
    }
    data = _call(params)
    results = data.get("result", [])
    if isinstance(results, list) and len(results) > 0:
        return results[0]
    return None


def get_contract_abi(token_address: str) -> Optional[list]:
    """
    Return the verified ABI for the contract if available.
    Used for mint/pause flag detection.

    Returns None if the contract is not verified.
    REAL_BLOCKCHAIN data.
    """
    params = {
        "module": "contract",
        "action": "getabi",
        "address": token_address,
    }
    try:
        data = _call(params)
        import json
        abi_val = data.get("result", "")
        if isinstance(abi_val, list):
            return abi_val
        if isinstance(abi_val, str) and abi_val.startswith("["):
            return json.loads(abi_val)
    except Exception:
        pass
    return None


def data_mode() -> str:
    """Return 'REAL_BLOCKCHAIN' if API key is configured, else 'MOCK'."""
    return "REAL_BLOCKCHAIN" if _get_api_key() else "MOCK"
