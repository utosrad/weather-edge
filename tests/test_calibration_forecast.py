"""Calibration, forecast summarisation, and backtest scoring tests."""

from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from weather_edge.calibration import (
    ErrorSample,
    base_rate_brier,
    bias_f,
    brier_score,
    fit_horizon_sigma,
    reliability_table,
)
from weather_edge.forecast import ForecastError, summarise


# --- Calibration ---------------------------------------------------------


def _samples_with_known_sigma(base: float, scale: float, n: int = 400, seed: int = 7):
    """Draw errors from the exact model we intend to recover."""
    rng = np.random.default_rng(seed)
    out = []
    for lead in np.linspace(6, 168, n):
        sigma = base * np.sqrt(1 + lead / scale)
        out.append(
            ErrorSample(
                lead_time_hours=float(lead),
                forecast_f=70.0,
                actual_f=70.0 + float(rng.normal(0.0, sigma)),
            )
        )
    return out


def test_fit_recovers_a_known_sigma_model():
    """If error really does grow as sqrt(lead), the fit should find the parameters."""
    samples = _samples_with_known_sigma(base=2.0, scale=48.0, n=4000)
    model, r2 = fit_horizon_sigma(samples, n_bins=8)

    assert model.base_f == pytest.approx(2.0, rel=0.25)
    assert r2 > 0.8
    assert model.sigma_f(168) > model.sigma_f(12)


def test_fit_reports_low_r_squared_when_the_shape_is_wrong():
    """Constant error across horizons does not fit a growth curve well."""
    rng = np.random.default_rng(3)
    samples = [
        ErrorSample(lead_time_hours=float(h), forecast_f=70.0, actual_f=70.0 + rng.normal(0, 3.0))
        for h in np.linspace(6, 168, 2000)
    ]
    _, r2 = fit_horizon_sigma(samples, n_bins=8)
    assert r2 < 0.8


def test_bias_detects_a_warm_forecast():
    samples = [ErrorSample(24.0, 70.0, 72.0) for _ in range(10)]
    assert bias_f(samples) == pytest.approx(2.0)


def test_fit_refuses_tiny_samples():
    with pytest.raises(ValueError):
        fit_horizon_sigma([ErrorSample(24.0, 70.0, 71.0)], n_bins=6)


# --- Scoring -------------------------------------------------------------


def test_perfect_predictions_score_zero():
    assert brier_score([1.0, 0.0, 1.0], [True, False, True]) == pytest.approx(0.0)


def test_confidently_wrong_scores_one():
    assert brier_score([0.0, 1.0], [True, False]) == pytest.approx(1.0)


def test_base_rate_is_the_benchmark_to_beat():
    outcomes = [True] * 30 + [False] * 70
    # Always predicting 0.30 is exactly the base-rate strategy.
    assert brier_score([0.30] * 100, outcomes) == pytest.approx(base_rate_brier(outcomes))


def test_brier_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        brier_score([0.5, 0.5], [True])


def test_reliability_buckets_track_realised_frequency():
    # 100 predictions at 0.8 that resolve true 80% of the time.
    probs = [0.8] * 100
    outcomes = [True] * 80 + [False] * 20
    table = reliability_table(probs, outcomes, n_bins=10)
    row = next(r for r in table if r["n"] == 100)
    assert row["predicted"] == pytest.approx(0.8)
    assert row["realised"] == pytest.approx(0.8)


def test_reliability_includes_the_top_edge():
    table = reliability_table([1.0], [True], n_bins=10)
    assert len(table) == 1
    assert table[0]["n"] == 1


# --- Forecast summarisation ----------------------------------------------


def _hours(tz_name: str, day: date, temps: list[float]):
    tz = ZoneInfo(tz_name)
    start = datetime.combine(day, time.min, tzinfo=tz)
    return [(start.replace(hour=i).astimezone(timezone.utc), t) for i, t in enumerate(temps)]


def test_summarise_uses_local_day_boundaries():
    """Regression: UTC bucketing mixes two local days for anywhere east of GMT."""
    tz = ZoneInfo("Asia/Seoul")
    target = date(2026, 8, 8)

    on_day = _hours("Asia/Seoul", target, [70.0] * 12 + [90.0] * 12)
    # Late on the previous local day, which is still Aug 8 in UTC.
    prior = _hours("Asia/Seoul", date(2026, 8, 7), [120.0] * 24)

    now = datetime(2026, 8, 7, 0, 0, tzinfo=timezone.utc)
    forecast = summarise(on_day + prior, target, tz, now)

    assert forecast.high_f == 90.0, "the 120F hours belong to Aug 7 local, not Aug 8"
    assert forecast.low_f == 70.0


def test_summarise_computes_the_statistics():
    tz = ZoneInfo("Europe/London")
    target = date(2026, 8, 8)
    hourly = _hours("Europe/London", target, [60.0, 70.0, 80.0])
    now = datetime(2026, 8, 7, 12, 0, tzinfo=timezone.utc)

    f = summarise(hourly, target, tz, now)
    assert f.high_f == 80.0
    assert f.low_f == 60.0
    assert f.mean_f == pytest.approx(70.0)
    assert f.lead_time_hours > 0


def test_summarise_raises_rather_than_guessing():
    """The predecessor silently fell back to every hour in the payload."""
    tz = ZoneInfo("Europe/London")
    hourly = _hours("Europe/London", date(2026, 8, 1), [60.0, 70.0])
    now = datetime(2026, 8, 7, 12, 0, tzinfo=timezone.utc)

    with pytest.raises(ForecastError):
        summarise(hourly, date(2026, 8, 8), tz, now)
