"""Fit and score the forecast error model.

Sigma is the only parameter that decides whether an edge is real, so it gets
fitted against realised forecast error rather than assumed. Everything here
works on a history of (lead_time_hours, forecast_f, actual_f) rows.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import curve_fit

from weather_edge.pricing import HorizonSigma


@dataclass(frozen=True)
class ErrorSample:
    """One realised forecast error."""

    lead_time_hours: float
    forecast_f: float
    actual_f: float

    @property
    def error_f(self) -> float:
        return self.actual_f - self.forecast_f


def load_history(path: str | Path) -> list[ErrorSample]:
    """Read forecast history from CSV.

    Expected columns: lead_time_hours, forecast_f, actual_f
    """
    rows: list[ErrorSample] = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                ErrorSample(
                    lead_time_hours=float(row["lead_time_hours"]),
                    forecast_f=float(row["forecast_f"]),
                    actual_f=float(row["actual_f"]),
                )
            )
    if not rows:
        raise ValueError(f"no rows found in {path}")
    return rows


def bias_f(samples: Sequence[ErrorSample]) -> float:
    """Mean signed error. Non-zero means the forecast runs warm or cold."""
    return float(np.mean([s.error_f for s in samples]))


def fit_horizon_sigma(
    samples: Sequence[ErrorSample], n_bins: int = 6
) -> tuple[HorizonSigma, float]:
    """Fit sigma(h) = base * sqrt(1 + h / scale) to realised error.

    Bins samples by lead time, takes the standard deviation of error within each
    bin, and least-squares fits the curve through those points.

    Returns the fitted model and the R^2 of the fit. A low R^2 means error does
    not grow with the assumed shape and the model should not be trusted.
    """
    if len(samples) < n_bins * 2:
        raise ValueError(
            f"need at least {n_bins * 2} samples to fit {n_bins} bins, got {len(samples)}"
        )

    leads = np.array([s.lead_time_hours for s in samples])
    errors = np.array([s.error_f for s in samples])

    edges = np.quantile(leads, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        raise ValueError("lead times show too little spread to fit a horizon model")

    centres: list[float] = []
    sigmas: list[float] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (leads >= lo) & (leads <= hi)
        if mask.sum() < 2:
            continue
        centres.append(float(leads[mask].mean()))
        sigmas.append(float(errors[mask].std(ddof=1)))

    if len(centres) < 2:
        raise ValueError("not enough populated bins to fit a horizon model")

    x = np.array(centres)
    y = np.array(sigmas)

    def curve(h: np.ndarray, base: float, scale: float) -> np.ndarray:
        return base * np.sqrt(1.0 + h / scale)

    (base, scale), _ = curve_fit(
        curve, x, y, p0=[max(y[0], 0.5), max(x.mean(), 1.0)], maxfev=20000
    )
    base, scale = abs(float(base)), abs(float(scale))

    residuals = y - curve(x, base, scale)
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return HorizonSigma(base_f=base, scale_hours=scale), r_squared


def brier_score(probabilities: Iterable[float], outcomes: Iterable[bool]) -> float:
    """Mean squared error of probabilistic forecasts. Lower is better.

    Always compare against the base rate. A model that cannot beat predicting
    the unconditional frequency has no edge to trade on.
    """
    p = np.asarray(list(probabilities), dtype=float)
    y = np.asarray([1.0 if o else 0.0 for o in outcomes], dtype=float)
    if len(p) != len(y):
        raise ValueError(f"length mismatch: {len(p)} probabilities, {len(y)} outcomes")
    if len(p) == 0:
        raise ValueError("cannot score an empty set")
    return float(np.mean((p - y) ** 2))


def base_rate_brier(outcomes: Sequence[bool]) -> float:
    """Brier score of always predicting the base rate. The bar to clear."""
    y = np.asarray([1.0 if o else 0.0 for o in outcomes], dtype=float)
    if len(y) == 0:
        raise ValueError("cannot score an empty set")
    return float(np.mean((y.mean() - y) ** 2))


def reliability_table(
    probabilities: Sequence[float], outcomes: Sequence[bool], n_bins: int = 10
) -> list[dict[str, float]]:
    """Bucket predictions and compare predicted to realised frequency.

    A calibrated model has predicted ~= realised in every populated bucket.
    """
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray([1.0 if o else 0.0 for o in outcomes], dtype=float)
    if len(p) != len(y):
        raise ValueError(f"length mismatch: {len(p)} probabilities, {len(y)} outcomes")

    table: list[dict[str, float]] = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        if not mask.any():
            continue
        table.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "n": int(mask.sum()),
                "predicted": float(p[mask].mean()),
                "realised": float(y[mask].mean()),
            }
        )
    return table
