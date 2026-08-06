"""Position sizing.

Binary contracts settle at $1 or $0, so a YES bought at price p returns
(1 - p) / p per dollar risked on a win and loses the stake otherwise. That is a
clean Kelly problem.

Kelly assumes your probability is correct. Ours comes from a fitted sigma on a
noisy forecast, so full Kelly is far too aggressive: overestimating your edge
compounds into ruin faster than underestimating it costs you. Trade a fraction.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SizingPolicy:
    """Bankroll rules applied on top of the Kelly fraction.

    kelly_fraction: multiplier on full Kelly. 0.25 is a common default.
    max_bankroll_fraction: hard cap on any single position.
    min_stake_usd: below this, fees and slippage eat the edge.
    bankroll_floor_usd: stop trading entirely below this balance.
    """

    kelly_fraction: float = 0.25
    max_bankroll_fraction: float = 0.02
    min_stake_usd: float = 1.0
    bankroll_floor_usd: float = 10.0

    def __post_init__(self) -> None:
        if not 0 < self.kelly_fraction <= 1:
            raise ValueError(f"kelly_fraction must be in (0, 1], got {self.kelly_fraction}")
        if not 0 < self.max_bankroll_fraction <= 1:
            raise ValueError(
                f"max_bankroll_fraction must be in (0, 1], got {self.max_bankroll_fraction}"
            )


def kelly_fraction_binary(fair: float, price: float) -> float:
    """Full-Kelly fraction of bankroll for a binary contract bought at `price`.

    Buying YES at price p: stake p per contract, receive 1 on a win.
    Net odds b = (1 - p) / p, win probability q = fair.
    Kelly f* = (b * q - (1 - q)) / b, which reduces to (q - p) / (1 - p).

    Returns 0 when there is no edge. Never returns a negative size: taking the
    other side is a separate decision made in strategy.py, because on Polymarket
    it is a different contract with its own book.
    """
    if not 0 < price < 1:
        raise ValueError(f"price must be strictly between 0 and 1, got {price}")
    if not 0 <= fair <= 1:
        raise ValueError(f"fair must be in [0, 1], got {fair}")

    f = (fair - price) / (1.0 - price)
    return max(0.0, f)


def stake_usd(
    fair: float,
    price: float,
    bankroll_usd: float,
    policy: SizingPolicy,
) -> float:
    """Dollar stake for one position, or 0.0 when the trade should be skipped.

    Applies fractional Kelly, then the per-position cap, then the floors.
    """
    if bankroll_usd <= policy.bankroll_floor_usd:
        return 0.0

    full = kelly_fraction_binary(fair, price)
    if full <= 0:
        return 0.0

    fraction = min(full * policy.kelly_fraction, policy.max_bankroll_fraction)
    stake = bankroll_usd * fraction

    if stake < policy.min_stake_usd:
        return 0.0

    # Never stake past the floor.
    return min(stake, bankroll_usd - policy.bankroll_floor_usd)
