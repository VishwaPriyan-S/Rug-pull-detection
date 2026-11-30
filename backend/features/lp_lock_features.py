
"""
LP lock percentage calculation.

The input must contain lock records verified from a recognised
liquidity-locker contract.

Each record:
{
    "amount": 500000,
    "unlock_timestamp": 1800000000,
    "verified": True
}
"""

MISSING = -1.0


def calculate_lp_lock_percentage(
    total_lp_supply: int,
    lock_records: list[dict],
    analysis_timestamp: int,
) -> float:
    """
    Percentage of LP supply covered by verified, active locks.

    Only count a lock if:
      - The locker adapter verified the record.
      - The lock has not expired at analysis_timestamp.
    """

    if total_lp_supply <= 0:
        return MISSING

    locked_amount = 0

    for record in lock_records:
        if not record.get("verified", False):
            continue

        unlock_timestamp = int(
            record.get("unlock_timestamp", 0)
        )

        amount = int(record.get("amount", 0))

        if amount <= 0:
            continue

        # Only count locks active at the analysis time.
        if unlock_timestamp > analysis_timestamp:
            locked_amount += amount

    percentage = (
        locked_amount / total_lp_supply
    ) * 100.0

    # Protect against inconsistent or duplicated lock records.
    return round(min(percentage, 100.0), 4)
