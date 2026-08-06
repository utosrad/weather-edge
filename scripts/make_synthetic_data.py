"""Generate synthetic data so the pipeline can be run end to end without API keys.

This exists to demonstrate the machinery, not to demonstrate edge. The data is
drawn from the same family of distributions the model assumes, so the model
will of course fit it. Numbers produced from this data say nothing about
whether the strategy makes money on real markets.

Reproducible: fixed seed, no wall-clock reads.

    python scripts/make_synthetic_data.py
"""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

SEED = 20260806
DATA = Path(__file__).resolve().parent.parent / "data"

# The "true" error process the synthetic world runs on. Calibration should
# recover something close to these two numbers.
TRUE_SIGMA_BASE_F = 2.4
TRUE_SIGMA_SCALE_HOURS = 60.0

CITIES = ["London", "New York", "Seoul", "Chicago", "Paris"]
CITY_CLIMATE_F = {
    "London": 72.0,
    "New York": 84.0,
    "Seoul": 86.0,
    "Chicago": 82.0,
    "Paris": 78.0,
}


def true_sigma(lead_hours: float) -> float:
    return TRUE_SIGMA_BASE_F * np.sqrt(1.0 + lead_hours / TRUE_SIGMA_SCALE_HOURS)


def write_forecast_history(rng: np.random.Generator, n: int = 1200) -> Path:
    """Forecast/actual pairs across a spread of lead times."""
    path = DATA / "forecast_history_synthetic.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lead_time_hours", "forecast_f", "actual_f"])
        for _ in range(n):
            lead = float(rng.uniform(6, 168))
            forecast = float(rng.normal(78.0, 9.0))
            actual = forecast + float(rng.normal(0.0, true_sigma(lead)))
            w.writerow([f"{lead:.2f}", f"{forecast:.2f}", f"{actual:.2f}"])
    return path


def write_markets(rng: np.random.Generator, n: int = 500) -> Path:
    """Settled markets whose quoted prices are deliberately noisy.

    Prices are the true probability plus a mispricing term, so a correctly
    calibrated model has something to find. Real books are not this generous.
    """
    from scipy.stats import norm

    path = DATA / "markets_synthetic.csv"
    start = date(2026, 1, 1)

    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "question",
                "settle_date",
                "decision_time",
                "forecast_high_f",
                "forecast_low_f",
                "forecast_mean_f",
                "yes_price",
                "no_price",
                "depth_usd",
                "resolved_yes",
            ]
        )

        for i in range(n):
            city = CITIES[i % len(CITIES)]
            settle = start + timedelta(days=i // 2)
            lead = float(rng.uniform(12, 144))
            decision = datetime.combine(settle, datetime.min.time()) - timedelta(hours=lead)

            forecast_high = float(rng.normal(CITY_CLIMATE_F[city], 7.0))
            forecast_low = forecast_high - float(rng.uniform(12, 22))
            forecast_mean = (forecast_high + forecast_low) / 2.0

            # Threshold near the forecast so the market is not trivially decided.
            threshold_f = forecast_high + float(rng.normal(0.0, 4.0))
            threshold_c = round((threshold_f - 32.0) * 5.0 / 9.0)

            sigma = true_sigma(lead)
            actual_high = forecast_high + float(rng.normal(0.0, sigma))
            resolved_yes = actual_high > (threshold_c * 9.0 / 5.0 + 32.0)

            true_p = float(1.0 - norm.cdf((threshold_c * 9.0 / 5.0 + 32.0 - forecast_high) / sigma))
            mispricing = float(rng.normal(0.0, 0.06))
            yes_price = min(0.97, max(0.03, true_p + mispricing))

            w.writerow(
                [
                    f"Will the high temperature in {city} exceed {threshold_c}C?",
                    settle.isoformat(),
                    decision.isoformat(),
                    f"{forecast_high:.2f}",
                    f"{forecast_low:.2f}",
                    f"{forecast_mean:.2f}",
                    f"{yes_price:.4f}",
                    f"{1.0 - yes_price:.4f}",
                    "500",
                    "true" if resolved_yes else "false",
                ]
            )
    return path


def main() -> None:
    DATA.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    h = write_forecast_history(rng)
    m = write_markets(rng)
    print(f"wrote {h}")
    print(f"wrote {m}")


if __name__ == "__main__":
    main()
