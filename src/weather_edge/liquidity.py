"""Order book depth and executable size.

The naive liquidity check sums every ask on the book. That number is close to
meaningless: it counts size offered at 40c when you are only willing to pay 6c,
so a market with one resting share at your price and a wall far above it looks
deep. What matters is how much you can fill at or under your limit, and what
your average fill price actually is once you walk the book.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Level:
    """One price level on the book."""

    price: float
    size: float

    def __post_init__(self) -> None:
        if not 0 < self.price < 1:
            raise ValueError(f"price must be strictly between 0 and 1, got {self.price}")
        if self.size < 0:
            raise ValueError(f"size cannot be negative, got {self.size}")


@dataclass(frozen=True)
class Fill:
    """Result of walking the book for a target notional."""

    shares: float
    notional_usd: float
    avg_price: float
    filled_fully: bool

    @property
    def slippage_vs(self) -> float:
        """Average fill price. Compare against the top of book for slippage."""
        return self.avg_price


def executable_depth_usd(asks: Sequence[Level], limit_price: float) -> float:
    """Notional available at or below `limit_price`."""
    return sum(lv.price * lv.size for lv in asks if lv.price <= limit_price)


def walk_book(asks: Sequence[Level], target_usd: float, limit_price: float) -> Fill:
    """Simulate a buy of `target_usd` notional, respecting `limit_price`.

    Consumes levels in ascending price order and stops at the limit. Returns a
    partial fill rather than pretending the whole order lands at top of book.
    """
    if target_usd <= 0:
        raise ValueError(f"target_usd must be positive, got {target_usd}")

    eligible = sorted((lv for lv in asks if lv.price <= limit_price), key=lambda lv: lv.price)

    shares = 0.0
    spent = 0.0
    for level in eligible:
        remaining = target_usd - spent
        if remaining <= 0:
            break
        level_notional = level.price * level.size
        if level_notional <= remaining:
            shares += level.size
            spent += level_notional
        else:
            take = remaining / level.price
            shares += take
            spent += remaining
            break

    if shares == 0:
        return Fill(shares=0.0, notional_usd=0.0, avg_price=0.0, filled_fully=False)

    return Fill(
        shares=shares,
        notional_usd=spent,
        avg_price=spent / shares,
        filled_fully=spent >= target_usd - 1e-9,
    )


def slippage(fill: Fill, asks: Sequence[Level]) -> float:
    """Average fill price minus best ask, in probability points."""
    eligible = [lv for lv in asks if lv.size > 0]
    if not eligible or fill.shares == 0:
        return 0.0
    best = min(lv.price for lv in eligible)
    return fill.avg_price - best
