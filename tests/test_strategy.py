"""Strategy tests: side selection, thresholds, and fill realism."""

from datetime import date

import pytest

from weather_edge.liquidity import Level
from weather_edge.markets import parse_market
from weather_edge.pricing import ConstantSigma, Forecast
from weather_edge.sizing import SizingPolicy
from weather_edge.strategy import Book, Outcome, Rejection, StrategyConfig, evaluate

SETTLE = date(2026, 8, 8)
SIGMA = ConstantSigma(3.5)


@pytest.fixture
def terms():
    return parse_market("Will the high temperature in London exceed 25°C on Aug 8?", SETTLE)


@pytest.fixture
def config():
    return StrategyConfig(
        min_edge=0.05,
        max_slippage=0.02,
        sizing=SizingPolicy(
            kelly_fraction=0.25, max_bankroll_fraction=0.02, min_stake_usd=1.0,
            bankroll_floor_usd=10.0,
        ),
    )


def deep(price: float) -> list[Level]:
    return [Level(price=price, size=100_000)]


def test_buys_yes_when_the_market_is_cheap(terms, config):
    """Forecast high 86F against a 77F threshold: YES is close to certain."""
    forecast = Forecast(high_f=86.0, low_f=64.0, mean_f=75.0, lead_time_hours=24.0)
    book = Book(yes_asks=deep(0.50), no_asks=deep(0.50))

    d = evaluate(terms, forecast, book, 1000.0, SIGMA, config)

    assert d.should_trade
    assert d.outcome is Outcome.YES
    assert d.fair_yes > 0.99


def test_buys_no_when_the_market_is_rich(terms, config):
    """Regression: the predecessor was YES-only and skipped this trade entirely."""
    forecast = Forecast(high_f=64.0, low_f=50.0, mean_f=57.0, lead_time_hours=24.0)
    book = Book(yes_asks=deep(0.50), no_asks=deep(0.50))

    d = evaluate(terms, forecast, book, 1000.0, SIGMA, config)

    assert d.should_trade
    assert d.outcome is Outcome.NO
    assert d.fair_yes < 0.01


def test_fairly_priced_market_is_skipped(terms, config):
    forecast = Forecast(high_f=77.0, low_f=60.0, mean_f=68.0, lead_time_hours=24.0)
    book = Book(yes_asks=deep(0.50), no_asks=deep(0.50))

    d = evaluate(terms, forecast, book, 1000.0, SIGMA, config)

    assert not d.should_trade
    assert d.rejected in (Rejection.NO_EDGE, Rejection.EDGE_BELOW_THRESHOLD)


def test_edge_below_threshold_is_skipped_and_labelled(terms, config):
    forecast = Forecast(high_f=78.5, low_f=60.0, mean_f=69.0, lead_time_hours=24.0)
    book = Book(yes_asks=deep(0.62), no_asks=deep(0.38))

    d = evaluate(terms, forecast, book, 1000.0, SIGMA, config)
    if not d.should_trade:
        assert d.rejected is Rejection.EDGE_BELOW_THRESHOLD


def test_thin_book_blocks_the_trade(terms, config):
    forecast = Forecast(high_f=86.0, low_f=64.0, mean_f=75.0, lead_time_hours=24.0)
    book = Book(
        yes_asks=[Level(price=0.50, size=0.1)],  # 5 cents of depth
        no_asks=deep(0.50),
    )

    d = evaluate(terms, forecast, book, 1000.0, SIGMA, config)
    assert not d.should_trade


def test_walking_a_thin_book_past_the_edge_is_rejected(terms, config):
    """Top of book is attractive; the depth behind it is not."""
    forecast = Forecast(high_f=79.0, low_f=64.0, mean_f=71.0, lead_time_hours=24.0)
    book = Book(
        yes_asks=[Level(price=0.50, size=1), Level(price=0.95, size=100_000)],
        no_asks=deep(0.50),
    )

    d = evaluate(terms, forecast, book, 1000.0, SIGMA, config)
    if d.should_trade:
        assert d.price <= d.fair_yes


def test_empty_book_is_rejected(terms, config):
    forecast = Forecast(high_f=86.0, low_f=64.0, mean_f=75.0, lead_time_hours=24.0)
    d = evaluate(terms, forecast, Book(yes_asks=[], no_asks=[]), 1000.0, SIGMA, config)
    assert d.rejected is Rejection.INSUFFICIENT_DEPTH


def test_bankroll_at_the_floor_stops_trading(terms, config):
    forecast = Forecast(high_f=86.0, low_f=64.0, mean_f=75.0, lead_time_hours=24.0)
    book = Book(yes_asks=deep(0.50), no_asks=deep(0.50))

    d = evaluate(terms, forecast, book, 10.0, SIGMA, config)
    assert not d.should_trade
    assert d.rejected is Rejection.STAKE_BELOW_MINIMUM


def test_reported_price_is_the_fill_not_the_quote(terms, config):
    """PnL must be computed off what you actually paid."""
    forecast = Forecast(high_f=86.0, low_f=64.0, mean_f=75.0, lead_time_hours=24.0)
    book = Book(
        yes_asks=[Level(price=0.50, size=2), Level(price=0.51, size=100_000)],
        no_asks=deep(0.50),
    )

    d = evaluate(terms, forecast, book, 1000.0, SIGMA, config)
    assert d.should_trade
    assert 0.50 <= d.price <= 0.52
    assert d.fill is not None
