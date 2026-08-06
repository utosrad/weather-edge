"""Configuration, read from the environment.

Nothing here has a secret default. Sigma in particular has no default at all:
the whole point of this project is that the width of the distribution is the
parameter that decides whether an edge is real, so it must be fitted before the
tool will price anything.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from weather_edge.pricing import HorizonSigma
from weather_edge.sizing import SizingPolicy
from weather_edge.strategy import StrategyConfig


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or unusable."""


def _env_float(name: str, default: float | None = None) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        if default is None:
            raise ConfigError(f"{name} is required")
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    """Everything the CLI needs to run."""

    tomorrow_io_api_key: str
    dry_run: bool
    bankroll_usd: float
    cities: tuple[str, ...]
    sigma: HorizonSigma
    strategy: StrategyConfig

    @classmethod
    def from_env(cls) -> "Settings":
        api_key = os.getenv("TOMORROW_IO_API_KEY", "").strip()
        if not api_key:
            raise ConfigError("TOMORROW_IO_API_KEY is required")

        # No defaults. Run `weather-edge calibrate` and paste the output.
        try:
            base_f = _env_float("WEATHER_EDGE_SIGMA_BASE_F")
            scale_hours = _env_float("WEATHER_EDGE_SIGMA_SCALE_HOURS")
        except ConfigError as exc:
            raise ConfigError(
                f"{exc}. Sigma is not optional and has no sensible default. "
                "Fit it against your own forecast history with: "
                "weather-edge calibrate --history data/forecast_history.csv"
            ) from exc

        cities = tuple(
            c.strip()
            for c in os.getenv("WEATHER_EDGE_CITIES", "London,New York,Seoul").split(",")
            if c.strip()
        )

        return cls(
            tomorrow_io_api_key=api_key,
            dry_run=_env_bool("WEATHER_EDGE_DRY_RUN", True),
            bankroll_usd=_env_float("WEATHER_EDGE_BANKROLL_USD", 100.0),
            cities=cities,
            sigma=HorizonSigma(base_f=base_f, scale_hours=scale_hours),
            strategy=StrategyConfig(
                min_edge=_env_float("WEATHER_EDGE_MIN_EDGE", 0.05),
                max_slippage=_env_float("WEATHER_EDGE_MAX_SLIPPAGE", 0.02),
                sizing=SizingPolicy(
                    kelly_fraction=_env_float("WEATHER_EDGE_KELLY_FRACTION", 0.25),
                    max_bankroll_fraction=_env_float("WEATHER_EDGE_MAX_POSITION", 0.02),
                    min_stake_usd=_env_float("WEATHER_EDGE_MIN_STAKE_USD", 1.0),
                    bankroll_floor_usd=_env_float("WEATHER_EDGE_BANKROLL_FLOOR_USD", 10.0),
                ),
            ),
        )
