"""Pricing tests, including regressions for the bugs this rewrite fixes."""

import pytest

from weather_edge.pricing import (
    ConstantSigma,
    Forecast,
    HorizonSigma,
    Side,
    Statistic,
    edge,
    fair_probability,
)


@pytest.fixture
def hot_day():
    """A day forecast to peak at 86F but average only 75F."""
    return Forecast(high_f=86.0, low_f=64.0, mean_f=75.0, lead_time_hours=24.0)


def test_prices_high_markets_off_the_high_not_the_mean(hot_day):
    """Regression: the predecessor priced daily-high markets off the daily mean.

    With a threshold sitting between the mean and the high, the two choices land
    on opposite sides of even money, which is the difference between a trade and
    an anti-trade.
    """
    sigma = ConstantSigma(3.5)
    threshold = 80.0  # above the 75F mean, below the 86F high

    correct = fair_probability(hot_day, threshold, Statistic.HIGH, Side.ABOVE, sigma)
    off_mean = fair_probability(hot_day, threshold, Statistic.MEAN, Side.ABOVE, sigma)

    assert correct > 0.9, "86F high vs an 80F threshold should be a heavy favourite"
    assert off_mean < 0.1, "75F mean vs an 80F threshold looks like a heavy underdog"


def test_above_and_below_are_complements(hot_day):
    sigma = ConstantSigma(4.0)
    above = fair_probability(hot_day, 85.0, Statistic.HIGH, Side.ABOVE, sigma)
    below = fair_probability(hot_day, 85.0, Statistic.HIGH, Side.BELOW, sigma)
    assert above + below == pytest.approx(1.0, abs=1e-9)


def test_threshold_at_the_forecast_is_a_coin_flip(hot_day):
    sigma = ConstantSigma(3.5)
    p = fair_probability(hot_day, hot_day.high_f, Statistic.HIGH, Side.ABOVE, sigma)
    assert p == pytest.approx(0.5, abs=1e-9)


def test_wider_sigma_pulls_probability_toward_half(hot_day):
    tight = fair_probability(hot_day, 90.0, Statistic.HIGH, Side.ABOVE, ConstantSigma(2.0))
    wide = fair_probability(hot_day, 90.0, Statistic.HIGH, Side.ABOVE, ConstantSigma(10.0))
    assert tight < wide < 0.5


def test_horizon_sigma_grows_with_lead_time():
    model = HorizonSigma(base_f=2.0, scale_hours=48.0)
    assert model.sigma_f(0) == pytest.approx(2.0)
    assert model.sigma_f(48) == pytest.approx(2.0 * 2**0.5)
    assert model.sigma_f(168) > model.sigma_f(24) > model.sigma_f(6)


def test_longer_horizon_is_less_confident(hot_day):
    """Same forecast, further out, must price closer to even money."""
    model = HorizonSigma(base_f=2.0, scale_hours=48.0)
    near = Forecast(86.0, 64.0, 75.0, lead_time_hours=12.0)
    far = Forecast(86.0, 64.0, 75.0, lead_time_hours=168.0)

    p_near = fair_probability(near, 92.0, Statistic.HIGH, Side.ABOVE, model)
    p_far = fair_probability(far, 92.0, Statistic.HIGH, Side.ABOVE, model)
    assert p_far > p_near


def test_probability_stays_in_unit_interval(hot_day):
    sigma = ConstantSigma(1.0)
    assert fair_probability(hot_day, 200.0, Statistic.HIGH, Side.ABOVE, sigma) >= 0.0
    assert fair_probability(hot_day, -200.0, Statistic.HIGH, Side.ABOVE, sigma) <= 1.0


def test_edge_is_absolute_not_relative():
    """Two points of edge is two points, whether the contract is cheap or not."""
    assert edge(0.05, 0.03) == pytest.approx(0.02)
    assert edge(0.52, 0.50) == pytest.approx(0.02)


def test_rejects_nonpositive_sigma():
    with pytest.raises(ValueError):
        ConstantSigma(0.0)
    with pytest.raises(ValueError):
        HorizonSigma(base_f=-1.0, scale_hours=24.0)
