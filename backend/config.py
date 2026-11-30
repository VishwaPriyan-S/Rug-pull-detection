"""
config.py
---------
Central configuration for the rug-pull detection project.

All configurable values live here. To override, set environment variables
or create a .env file in the backend/ directory.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from backend/ directory if present
_env_file = Path(__file__).resolve().parent / ".env"
if _env_file.exists():
    load_dotenv(dotenv_path=_env_file)
else:
    load_dotenv()

# Silence Windows 11 Loky/joblib wmic warning
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

# ---------------------------------------------------------------------------
# Etherscan API
# ---------------------------------------------------------------------------

ETHERSCAN_API_KEY: str | None = os.environ.get("ETHERSCAN_API_KEY") or None

# ---------------------------------------------------------------------------
# Early-detection window
# ---------------------------------------------------------------------------

EARLY_HOURS: float = float(os.environ.get("EARLY_HOURS", 6.0))

# ---------------------------------------------------------------------------
# Risk thresholds
# ---------------------------------------------------------------------------

THRESHOLD_LOW:    float = float(os.environ.get("THRESHOLD_LOW",    0.33))
THRESHOLD_MEDIUM: float = float(os.environ.get("THRESHOLD_MEDIUM", 0.66))

# ---------------------------------------------------------------------------
# Chain filter (for training data)
# ---------------------------------------------------------------------------

CHAIN_FILTER: str = os.environ.get("CHAIN_FILTER", "ETH")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_config():
    print("=" * 50)
    print("  Project Configuration")
    print("=" * 50)
    print(f"  Etherscan API key : {'SET' if ETHERSCAN_API_KEY else 'NOT SET (mock mode)'}")
    print(f"  Early hours       : {EARLY_HOURS}")
    print(f"  Threshold LOW     : {THRESHOLD_LOW}")
    print(f"  Threshold MEDIUM  : {THRESHOLD_MEDIUM}")
    print(f"  Chain filter      : {CHAIN_FILTER}")
    print("=" * 50)


if __name__ == "__main__":
    print_config()
