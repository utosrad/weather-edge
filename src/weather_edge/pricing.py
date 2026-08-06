"""Fair-value pricing for temperature threshold markets.

A market like "Will the high temperature in London exceed 25C on Aug 8?" is a
binary option on a continuous underlying. Price it by putting a distribution on
the settlement temperature and integrating the tail.

Two things drive the answer and both are easy to get wrong:

1. Which statistic settles the market. A "daily high" market settles on the max
   of the day, not the daily mean. Pricing a high market off the mean biases
   every quote downward.
2. How wide the distribution is. Forecast error grows with lead time, so a fixed
   sigma prices a 7-day forecast with the same confidence as a 12-hour one.
   Sigma must come from calibration, so this module refuses to guess one.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from scipy.stats import norm


class Statistic(str, Enum):
    """Which daily statistic settles the market."""

    HIGH = "high"
    LOW = "low"
    MEAN = "mean"


class Side(str, Enum):
    """Which direction the threshold is tested in."""

    ABOVE = "above"
    BELOW = "below"


class SigmaModel(Protocol):
    """Maps forecast lead time to a standard deviation in degrees Fahrenheit."""

    def sigma_f(self, lead_time_hours: float) -> float: ...


@dataclass(frozen=True)
class ConstantSigma:
    """Fixed sigma at every horizon.

    Only appropriate when every market you price settles at roughly the same
    lead time. Prefer HorizonSigma otherwise.
    """

    value_f: float

    def __post_init__(self) -> None:
        if self.value_f <= 0:
            raise ValueError(f"sigma must be positive, got {self.value_f}")

    def sigma_f(self, lead_time_hours: float) -> float:
        return self.value_f


@dataclass(frozen=True)
class HorizonSigma:
    """Sigma that grows with the square root of lead time.

    sigma(h) = base_f * sqrt(1 + h / scale_hours)

    The sqrt shape is the standard diffusion assumption for forecast error
    growth. Both parameters must be fitted against realised forecast error;
    see calibration.fit_horizon_sigma. There is deliberately no default.
    """

    base_f: float
    scale_hours: float

    def __post_init__(self) -> None:
        if self.base_f <= 0:
            raise ValueError(f"base_f must be positive, got {self.base_f}")
        if self.scale_hours <= 0:
            raise ValueError(f"scale_hours must be positive, got {self.scale_hours}")

    def sigma_f(self, lead_time_hours: float) -> float:
        h = max(0.0, lead_time_hours)
        return self.base_f * (1.0 + h / self.scale_hours) ** 0.5


@dataclass(frozen=True)
class Forecast:
    """A point forecast for one city on one local calendar day."""

    high_f: float
    low_f: float
    mean_f: float
    lead_time_hours: float

    def statistic(self, stat: Statistic) -> float:
        if stat is Statistic.HIGH:
            return self.high_f
        if stat is Statistic.LOW:
            return self.low_f
        return self.mean_f


def fair_probability(
    forecast: Forecast,
    threshold_f: float,
    statistic: Statistic,
    side: Side,
    sigma_model: SigmaModel,
) -> float:
    """Probability the settling statistic lands on the winning side of the threshold.

    Centres a normal on the forecast value of the statistic the market actually
    settles on, with a width taken from the calibrated sigma model at this
    forecast's lead time, then integrates the relevant tail.
    """
    mu = forecast.statistic(statistic)
    sigma = sigma_model.sigma_f(forecast.lead_time_hours)
    if sigma <= 0:
        raise ValueError(f"sigma model returned non-positive sigma: {sigma}")

    z = (threshold_f - mu) / sigma
    p_below = float(norm.cdf(z))

    p = 1.0 - p_below if side is Side.ABOVE else p_below
    return min(1.0, max(0.0, p))


def edge(fair: float, market_price: float) -> float:
    """Absolute edge in probability points.

    Deliberately absolute rather than relative. Relative edge, (fair - price) /
    price, explodes on cheap contracts: a 1c market quoted at a 2c fair value
    shows a 100% edge while offering one point of actual advantage. Sizing off
    that number pushes the whole book into longshots.
    """
    return fair - market_price
