"""Turn a fair value and a book into a concrete trade decision.

YES and NO are separate tokens with separate books. When the model says a
contract is rich, the trade is to buy NO, not to walk away, so both sides get
evaluated and the better one wins.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from weather_edge.liquidity import Fill, Level, walk_book
from weather_edge.pricing import Forecast, SigmaModel, fair_probability
from weather_edge.markets import MarketTerms
from weather_edge.sizing import SizingPolicy, stake_usd


class Outcome(str, Enum):
    YES = "YES"
    NO = "NO"


class Rejection(str, Enum):
    """Why a candidate trade was not taken. Logged so skips are auditable."""

    NO_EDGE = "no_edge"
    EDGE_BELOW_THRESHOLD = "edge_below_threshold"
    STAKE_BELOW_MINIMUM = "stake_below_minimum"
    INSUFFICIENT_DEPTH = "insufficient_depth"
    SLIPPAGE_TOO_HIGH = "slippage_too_high"


@dataclass(frozen=True)
class Book:
    """Ask side of both tokens for one market."""

    yes_asks: Sequence[Level]
    no_asks: Sequence[Level]

    def best(self, outcome: Outcome) -> float | None:
        asks = self.yes_asks if outcome is Outcome.YES else self.no_asks
        live = [lv.price for lv in asks if lv.size > 0]
        return min(live) if live else None


@dataclass(frozen=True)
class Decision:
    """A trade to place, or a logged reason for skipping."""

    terms: MarketTerms
    fair_yes: float
    outcome: Outcome | None
    price: float | None
    edge: float | None
    stake_usd: float
    fill: Fill | None
    rejected: Rejection | None

    @property
    def should_trade(self) -> bool:
        return self.rejected is None and self.stake_usd > 0


@dataclass(frozen=True)
class StrategyConfig:
    """Thresholds applied to every candidate.

    min_edge is in probability points, not percent of price. Two points of edge
    on a 50c contract and on a 3c contract are the same expected value per
    dollar of exposure; relative edge would wrongly rank the 3c one far higher.
    """

    min_edge: float = 0.05
    max_slippage: float = 0.02
    sizing: SizingPolicy = SizingPolicy()


def evaluate(
    terms: MarketTerms,
    forecast: Forecast,
    book: Book,
    bankroll_usd: float,
    sigma_model: SigmaModel,
    config: StrategyConfig,
) -> Decision:
    """Price the market, pick a side, size it, and check it can actually fill."""
    fair_yes = fair_probability(
        forecast=forecast,
        threshold_f=terms.threshold_f,
        statistic=terms.statistic,
        side=terms.side,
        sigma_model=sigma_model,
    )

    def skip(reason: Rejection) -> Decision:
        return Decision(
            terms=terms,
            fair_yes=fair_yes,
            outcome=None,
            price=None,
            edge=None,
            stake_usd=0.0,
            fill=None,
            rejected=reason,
        )

    # Score both tokens. Fair value of NO is the complement of fair value of YES.
    candidates: list[tuple[Outcome, float, float]] = []
    for outcome, fair in ((Outcome.YES, fair_yes), (Outcome.NO, 1.0 - fair_yes)):
        price = book.best(outcome)
        if price is None:
            continue
        candidates.append((outcome, price, fair - price))

    if not candidates:
        return skip(Rejection.INSUFFICIENT_DEPTH)

    outcome, price, edge = max(candidates, key=lambda c: c[2])

    if edge <= 0:
        return skip(Rejection.NO_EDGE)
    if edge < config.min_edge:
        return skip(Rejection.EDGE_BELOW_THRESHOLD)

    fair = fair_yes if outcome is Outcome.YES else 1.0 - fair_yes
    stake = stake_usd(fair=fair, price=price, bankroll_usd=bankroll_usd, policy=config.sizing)
    if stake <= 0:
        return skip(Rejection.STAKE_BELOW_MINIMUM)

    # Only pay up to the point where the edge is exhausted.
    limit_price = min(fair, price + config.max_slippage)
    asks = book.yes_asks if outcome is Outcome.YES else book.no_asks
    fill = walk_book(asks, target_usd=stake, limit_price=limit_price)

    if fill.shares == 0:
        return skip(Rejection.INSUFFICIENT_DEPTH)
    # The minimum applies to what actually fills, not what we intended to buy.
    # A thin book can partial-fill to a few cents, where fees swamp the edge.
    if fill.notional_usd < config.sizing.min_stake_usd:
        return skip(Rejection.INSUFFICIENT_DEPTH)
    if fill.avg_price - price > config.max_slippage:
        return skip(Rejection.SLIPPAGE_TOO_HIGH)
    if fill.avg_price >= fair:
        return skip(Rejection.NO_EDGE)

    return Decision(
        terms=terms,
        fair_yes=fair_yes,
        outcome=outcome,
        price=fill.avg_price,
        edge=fair - fill.avg_price,
        stake_usd=fill.notional_usd,
        fill=fill,
        rejected=None,
    )
