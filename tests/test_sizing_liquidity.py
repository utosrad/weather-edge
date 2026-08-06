"""Sizing and order book tests."""

import pytest

from weather_edge.liquidity import Level, executable_depth_usd, slippage, walk_book
from weather_edge.sizing import SizingPolicy, kelly_fraction_binary, stake_usd


# --- Kelly ---------------------------------------------------------------


def test_no_edge_means_no_position():
    assert kelly_fraction_binary(fair=0.50, price=0.50) == 0.0


def test_negative_edge_is_clamped_not_inverted():
    """Taking the other side is strategy's call; sizing never returns a short."""
    assert kelly_fraction_binary(fair=0.30, price=0.60) == 0.0


def test_kelly_matches_closed_form():
    # f* = (q - p) / (1 - p)
    assert kelly_fraction_binary(fair=0.60, price=0.50) == pytest.approx(0.20)
    assert kelly_fraction_binary(fair=0.10, price=0.05) == pytest.approx(0.05 / 0.95)


def test_certain_win_bets_everything():
    assert kelly_fraction_binary(fair=1.0, price=0.5) == pytest.approx(1.0)


def test_kelly_rejects_degenerate_prices():
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            kelly_fraction_binary(fair=0.6, price=bad)


# --- Stake ---------------------------------------------------------------


def test_fractional_kelly_scales_the_bet():
    policy = SizingPolicy(kelly_fraction=0.25, max_bankroll_fraction=1.0, min_stake_usd=0.0)
    full = kelly_fraction_binary(0.60, 0.50)
    assert stake_usd(0.60, 0.50, 1000.0, policy) == pytest.approx(1000.0 * full * 0.25)


def test_position_cap_binds_before_kelly_does():
    policy = SizingPolicy(kelly_fraction=1.0, max_bankroll_fraction=0.02, min_stake_usd=0.0)
    assert stake_usd(0.95, 0.10, 1000.0, policy) == pytest.approx(20.0)


def test_stake_below_minimum_is_dropped():
    policy = SizingPolicy(kelly_fraction=0.25, max_bankroll_fraction=0.02, min_stake_usd=5.0)
    assert stake_usd(0.51, 0.50, 100.0, policy) == 0.0


def test_bankroll_floor_halts_trading():
    policy = SizingPolicy(bankroll_floor_usd=10.0)
    assert stake_usd(0.90, 0.10, 10.0, policy) == 0.0
    assert stake_usd(0.90, 0.10, 9.0, policy) == 0.0


def test_stake_never_breaches_the_floor():
    policy = SizingPolicy(
        kelly_fraction=1.0, max_bankroll_fraction=1.0, min_stake_usd=0.0, bankroll_floor_usd=10.0
    )
    assert stake_usd(1.0, 0.5, 12.0, policy) == pytest.approx(2.0)


# --- Order book ----------------------------------------------------------


def test_depth_ignores_size_above_the_limit():
    """Regression: the predecessor summed every ask regardless of price.

    One share at your limit plus a wall far above it is a thin market, not a
    deep one.
    """
    asks = [Level(price=0.05, size=20), Level(price=0.40, size=10_000)]
    assert executable_depth_usd(asks, limit_price=0.06) == pytest.approx(1.0)
    assert executable_depth_usd(asks, limit_price=0.50) == pytest.approx(4001.0)


def test_walk_book_consumes_cheapest_levels_first():
    asks = [Level(price=0.10, size=100), Level(price=0.05, size=100)]
    fill = walk_book(asks, target_usd=5.0, limit_price=0.20)
    assert fill.avg_price == pytest.approx(0.05)
    assert fill.shares == pytest.approx(100.0)
    assert fill.filled_fully


def test_walk_book_blends_across_levels():
    asks = [Level(price=0.05, size=100), Level(price=0.10, size=100)]
    # $5 clears level one, $5 more buys 50 shares at 0.10.
    fill = walk_book(asks, target_usd=10.0, limit_price=0.20)
    assert fill.shares == pytest.approx(150.0)
    assert fill.avg_price == pytest.approx(10.0 / 150.0)
    assert fill.filled_fully


def test_walk_book_reports_partial_fills_honestly():
    asks = [Level(price=0.05, size=10)]
    fill = walk_book(asks, target_usd=100.0, limit_price=0.20)
    assert fill.notional_usd == pytest.approx(0.5)
    assert not fill.filled_fully


def test_walk_book_respects_the_limit():
    asks = [Level(price=0.30, size=1000)]
    fill = walk_book(asks, target_usd=10.0, limit_price=0.10)
    assert fill.shares == 0.0
    assert not fill.filled_fully


def test_slippage_measured_against_best_ask():
    asks = [Level(price=0.05, size=100), Level(price=0.10, size=100)]
    fill = walk_book(asks, target_usd=10.0, limit_price=0.20)
    assert slippage(fill, asks) == pytest.approx(10.0 / 150.0 - 0.05)


def test_level_validates_price():
    with pytest.raises(ValueError):
        Level(price=1.5, size=10)
    with pytest.raises(ValueError):
        Level(price=0.5, size=-1)
