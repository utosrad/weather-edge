"""Replay historical markets to see whether the edge survives contact with settlement.

Reports two things that matter more than PnL on a small sample:

- Calibration. Do contracts priced at 30% win about 30% of the time? An
  uncalibrated model can show positive PnL purely from a lucky sample.
- PnL against the base rate. A strategy that cannot beat the Brier score of the
  unconditional frequency is not finding edge, it is taking variance.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Sequence

from weather_edge.calibration import base_rate_brier, brier_score, reliability_table
from weather_edge.liquidity import Level
from weather_edge.markets import MarketTerms, parse_market
from weather_edge.pricing import Forecast, SigmaModel
from weather_edge.strategy import Book, Decision, Outcome, StrategyConfig, evaluate


@dataclass(frozen=True)
class HistoricalMarket:
    """One settled market with the forecast that was available at decision time."""

    question: str
    settle_date: date
    decision_time: datetime
    forecast_high_f: float
    forecast_low_f: float
    forecast_mean_f: float
    yes_price: float
    no_price: float
    depth_usd: float
    resolved_yes: bool

    def to_book(self) -> Book:
        """Flat book at the quoted price with the recorded depth."""
        return Book(
            yes_asks=[Level(price=self.yes_price, size=self.depth_usd / self.yes_price)],
            no_asks=[Level(price=self.no_price, size=self.depth_usd / self.no_price)],
        )

    def to_forecast(self, terms: MarketTerms) -> Forecast:
        return Forecast(
            high_f=self.forecast_high_f,
            low_f=self.forecast_low_f,
            mean_f=self.forecast_mean_f,
            lead_time_hours=terms.lead_time_hours(self.decision_time),
        )


@dataclass
class Trade:
    """A filled position and its settlement."""

    question: str
    outcome: Outcome
    price: float
    stake_usd: float
    fair: float
    won: bool

    @property
    def pnl_usd(self) -> float:
        """Contracts settle at $1. Winning returns stake/price, losing returns 0."""
        if self.won:
            return self.stake_usd * (1.0 / self.price) - self.stake_usd
        return -self.stake_usd


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    skipped: int = 0
    starting_bankroll: float = 0.0
    ending_bankroll: float = 0.0
    predictions: list[float] = field(default_factory=list)
    outcomes: list[bool] = field(default_factory=list)

    @property
    def total_pnl_usd(self) -> float:
        return sum(t.pnl_usd for t in self.trades)

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def hit_rate(self) -> float:
        if not self.trades:
            return 0.0
        return sum(1 for t in self.trades if t.won) / len(self.trades)

    @property
    def total_staked_usd(self) -> float:
        return sum(t.stake_usd for t in self.trades)

    @property
    def roi(self) -> float:
        staked = self.total_staked_usd
        return self.total_pnl_usd / staked if staked > 0 else 0.0

    def calibration(self) -> dict:
        """Brier score of the model against the base-rate benchmark."""
        if not self.predictions:
            return {}
        model = brier_score(self.predictions, self.outcomes)
        base = base_rate_brier(self.outcomes)
        return {
            "n": len(self.predictions),
            "brier": model,
            "base_rate_brier": base,
            "skill_vs_base_rate": (base - model) / base if base > 0 else 0.0,
            "reliability": reliability_table(self.predictions, self.outcomes),
        }


def load_markets(path: str | Path) -> list[HistoricalMarket]:
    """Read settled markets from CSV."""
    out: list[HistoricalMarket] = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            out.append(
                HistoricalMarket(
                    question=row["question"],
                    settle_date=date.fromisoformat(row["settle_date"]),
                    decision_time=datetime.fromisoformat(row["decision_time"]).replace(
                        tzinfo=timezone.utc
                    ),
                    forecast_high_f=float(row["forecast_high_f"]),
                    forecast_low_f=float(row["forecast_low_f"]),
                    forecast_mean_f=float(row["forecast_mean_f"]),
                    yes_price=float(row["yes_price"]),
                    no_price=float(row["no_price"]),
                    depth_usd=float(row["depth_usd"]),
                    resolved_yes=row["resolved_yes"].strip().lower() in ("1", "true", "yes"),
                )
            )
    if not out:
        raise ValueError(f"no rows found in {path}")
    return out


def run(
    markets: Sequence[HistoricalMarket],
    sigma_model: SigmaModel,
    config: StrategyConfig,
    starting_bankroll_usd: float = 1000.0,
) -> BacktestResult:
    """Replay markets in settlement order, compounding the bankroll."""
    result = BacktestResult(
        starting_bankroll=starting_bankroll_usd,
        ending_bankroll=starting_bankroll_usd,
    )
    bankroll = starting_bankroll_usd

    for m in sorted(markets, key=lambda x: (x.settle_date, x.question)):
        terms = parse_market(m.question, m.settle_date)
        if terms is None:
            result.skipped += 1
            continue

        decision: Decision = evaluate(
            terms=terms,
            forecast=m.to_forecast(terms),
            book=m.to_book(),
            bankroll_usd=bankroll,
            sigma_model=sigma_model,
            config=config,
        )

        # Score calibration on every market priced, traded or not. Scoring only
        # the traded subset measures the filter, not the model.
        result.predictions.append(decision.fair_yes)
        result.outcomes.append(m.resolved_yes)

        if not decision.should_trade:
            result.skipped += 1
            continue

        won = m.resolved_yes if decision.outcome is Outcome.YES else not m.resolved_yes
        trade = Trade(
            question=m.question,
            outcome=decision.outcome,
            price=decision.price,
            stake_usd=decision.stake_usd,
            fair=decision.fair_yes,
            won=won,
        )
        result.trades.append(trade)
        bankroll += trade.pnl_usd

    result.ending_bankroll = bankroll
    return result
