"""Question parsing tests, including the year-as-Celsius regression."""

from datetime import date, datetime, timezone

import pytest

from weather_edge.markets import (
    MarketTerms,
    celsius_to_fahrenheit,
    parse_city,
    parse_market,
    parse_side,
    parse_statistic,
    parse_threshold_f,
)
from weather_edge.pricing import Side, Statistic

SETTLE = date(2026, 8, 8)


def test_year_is_not_read_as_a_celsius_threshold():
    """Regression: r"(\\d+)\\s*°?\\s*[Cc]" matched the year in "2024 Championship".

    A silent misparse is the worst failure mode here, because it produces a
    confident fair value for terms the contract does not have.
    """
    assert parse_threshold_f("Will the 2024 Championship be hot?") is None


def test_bare_unit_letter_must_stand_alone():
    assert parse_threshold_f("30 Chance of rain") is None
    assert parse_threshold_f("30C") == pytest.approx(86.0)
    assert parse_threshold_f("30 C") == pytest.approx(86.0)


@pytest.mark.parametrize(
    "text,expected_f",
    [
        ("above 25°C", celsius_to_fahrenheit(25)),
        ("above 25 C", celsius_to_fahrenheit(25)),
        ("above 25 Celsius", celsius_to_fahrenheit(25)),
        ("above 77°F", 77.0),
        ("above 77 F", 77.0),
        ("above 77 Fahrenheit", 77.0),
        ("below -5°C", celsius_to_fahrenheit(-5)),
    ],
)
def test_threshold_formats_and_unit_conversion(text, expected_f):
    assert parse_threshold_f(text) == pytest.approx(expected_f)


def test_conflicting_thresholds_are_rejected():
    """A range market is not something this module can price, so refuse it."""
    assert parse_threshold_f("between 20C and 25C") is None


def test_repeated_identical_threshold_is_fine():
    assert parse_threshold_f("above 25C (that is 25 Celsius)") == pytest.approx(
        celsius_to_fahrenheit(25)
    )


def test_longest_city_alias_wins():
    assert parse_city("high in New York City tomorrow") == "New York"
    assert parse_city("high in London tomorrow") == "London"


def test_city_matches_on_word_boundary():
    """"la" must not fire inside an unrelated word."""
    assert parse_city("will the atlas close higher") is None


def test_unknown_city_returns_none():
    assert parse_city("Will it be hot in Atlantis?") is None


@pytest.mark.parametrize("text", ["above 25C", "exceed 25C", "at least 25C", "hotter than 25C"])
def test_above_phrasings(text):
    assert parse_side(text) is Side.ABOVE


@pytest.mark.parametrize("text", ["below 25C", "under 25C", "at most 25C", "colder than 25C"])
def test_below_phrasings(text):
    assert parse_side(text) is Side.BELOW


def test_ambiguous_direction_is_rejected():
    assert parse_side("above 20C but below 30C") is None


def test_statistic_detection():
    assert parse_statistic("Will the daily low in Seoul be below 0C?") is Statistic.LOW
    assert parse_statistic("Will the high temperature in Paris exceed 30C?") is Statistic.HIGH
    # Unqualified temperature markets settle on the daily high.
    assert parse_statistic("Will Tokyo be above 30C?") is Statistic.HIGH


def test_parse_market_end_to_end():
    terms = parse_market("Will the high temperature in Seoul exceed 30°C on Aug 8?", SETTLE)
    assert terms is not None
    assert terms.city == "Seoul"
    assert terms.statistic is Statistic.HIGH
    assert terms.side is Side.ABOVE
    assert terms.threshold_f == pytest.approx(86.0)
    assert terms.timezone == "Asia/Seoul"


def test_parse_market_returns_none_on_any_ambiguity():
    assert parse_market("Will it rain in London?", SETTLE) is None
    assert parse_market("Will the high exceed 30C?", SETTLE) is None
    assert parse_market("Will Atlantis exceed 30C?", SETTLE) is None


def test_lead_time_uses_the_local_day_not_utc():
    """Seoul is UTC+9, so its local day ends nine hours before the UTC day does."""
    seoul = parse_market("Will the high in Seoul exceed 30C?", SETTLE)
    london = parse_market("Will the high in London exceed 30C?", SETTLE)
    now = datetime(2026, 8, 7, 0, 0, tzinfo=timezone.utc)

    assert seoul.lead_time_hours(now) < london.lead_time_hours(now)
    assert london.lead_time_hours(now) - seoul.lead_time_hours(now) == pytest.approx(8.0, abs=1.01)


def test_lead_time_requires_timezone_aware_now():
    terms = parse_market("Will the high in London exceed 30C?", SETTLE)
    with pytest.raises(ValueError):
        terms.lead_time_hours(datetime(2026, 8, 7, 0, 0))


def test_lead_time_never_negative():
    terms = parse_market("Will the high in London exceed 30C?", SETTLE)
    long_after = datetime(2027, 1, 1, tzinfo=timezone.utc)
    assert terms.lead_time_hours(long_after) == 0.0
