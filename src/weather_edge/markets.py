"""Parse Polymarket temperature questions into structured terms.

Getting this wrong is silent and expensive: a misparsed threshold produces a
confident fair value for a contract that settles on something else. So the
parser is strict and returns None rather than guessing.

The predecessor to this module matched r"(\\d+)\\s*°?\\s*[Cc]" for Celsius,
which happily reads "2024" out of "...Championship 2024" and prices a market
against a 2024 degree threshold. Unit markers here must be a standalone token.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Mapping
from zoneinfo import ZoneInfo

from weather_edge.pricing import Side, Statistic

# Cities and the timezone their local calendar day is defined in. A "daily high"
# market settles on the local day, so pricing it on UTC boundaries is wrong by
# up to a full day's temperature swing for anywhere far from Greenwich.
CITIES: Mapping[str, dict] = {
    "London": {"lat": 51.5074, "lon": -0.1278, "tz": "Europe/London"},
    "New York": {"lat": 40.7128, "lon": -74.0060, "tz": "America/New_York"},
    "Seoul": {"lat": 37.5665, "lon": 126.9780, "tz": "Asia/Seoul"},
    "Chicago": {"lat": 41.8781, "lon": -87.6298, "tz": "America/Chicago"},
    "Los Angeles": {"lat": 34.0522, "lon": -118.2437, "tz": "America/Los_Angeles"},
    "Miami": {"lat": 25.7617, "lon": -80.1918, "tz": "America/New_York"},
    "Moscow": {"lat": 55.7558, "lon": 37.6173, "tz": "Europe/Moscow"},
    "Paris": {"lat": 48.8566, "lon": 2.3522, "tz": "Europe/Paris"},
    "Tokyo": {"lat": 35.6762, "lon": 139.6503, "tz": "Asia/Tokyo"},
}

_CITY_ALIASES: Mapping[str, str] = {
    "london": "London",
    "new york": "New York",
    "new york city": "New York",
    "nyc": "New York",
    "seoul": "Seoul",
    "chicago": "Chicago",
    "los angeles": "Los Angeles",
    "la": "Los Angeles",
    "miami": "Miami",
    "moscow": "Moscow",
    "paris": "Paris",
    "tokyo": "Tokyo",
}

# A number followed by a degree marker. The unit must either follow a degree
# sign or stand alone as a word, so years and ordinary capitals never match.
_TEMP_PATTERN = re.compile(
    r"(?P<value>-?\d+(?:\.\d+)?)\s*(?:"
    r"°\s*(?P<unit_sym>[CF])\b"
    r"|(?P<unit_word>celsius|fahrenheit)\b"
    r"|(?P<unit_bare>[CF])(?![A-Za-z])"
    r")",
    re.IGNORECASE,
)

_ABOVE_TERMS = ("above", "exceed", "over", "higher than", "at least", "greater than", "or more", "hotter")
_BELOW_TERMS = ("below", "under", "lower than", "at most", "less than", "or fewer", "colder", "not exceed")

_HIGH_TERMS = ("high temperature", "highest temperature", "daily high", "max temperature", "high temp")
_LOW_TERMS = ("low temperature", "lowest temperature", "daily low", "min temperature", "low temp")


@dataclass(frozen=True)
class MarketTerms:
    """Everything needed to price one temperature market."""

    city: str
    threshold_f: float
    statistic: Statistic
    side: Side
    settle_date: date
    timezone: str

    @property
    def coordinates(self) -> tuple[float, float]:
        c = CITIES[self.city]
        return c["lat"], c["lon"]

    def lead_time_hours(self, now: datetime) -> float:
        """Hours from `now` until the end of the local settlement day."""
        tz = ZoneInfo(self.timezone)
        end_local = datetime.combine(self.settle_date, datetime.max.time(), tzinfo=tz)
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        return max(0.0, (end_local - now).total_seconds() / 3600.0)


def celsius_to_fahrenheit(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


def fahrenheit_to_celsius(f: float) -> float:
    return (f - 32.0) * 5.0 / 9.0


def parse_city(text: str) -> str | None:
    """Longest alias wins, so "new york city" is not truncated to "new york"."""
    lowered = text.lower()
    best: str | None = None
    best_len = 0
    for alias, canonical in _CITY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", lowered) and len(alias) > best_len:
            best, best_len = canonical, len(alias)
    return best


def parse_threshold_f(text: str) -> float | None:
    """Extract the threshold and normalise to Fahrenheit.

    Returns None when the question contains no unambiguous temperature, or more
    than one distinct threshold, since that means the question is a range or a
    multi-leg market this module is not equipped to price.
    """
    matches = list(_TEMP_PATTERN.finditer(text))
    if not matches:
        return None

    values: list[float] = []
    for m in matches:
        value = float(m.group("value"))
        unit = m.group("unit_sym") or m.group("unit_word") or m.group("unit_bare")
        unit = unit[0].upper()
        values.append(celsius_to_fahrenheit(value) if unit == "C" else value)

    if len({round(v, 6) for v in values}) != 1:
        return None
    return values[0]


def parse_statistic(text: str) -> Statistic:
    """Default to HIGH: unqualified temperature markets settle on the daily high."""
    lowered = text.lower()
    if any(t in lowered for t in _LOW_TERMS):
        return Statistic.LOW
    if any(t in lowered for t in _HIGH_TERMS):
        return Statistic.HIGH
    return Statistic.HIGH


def parse_side(text: str) -> Side | None:
    lowered = text.lower()
    above = any(t in lowered for t in _ABOVE_TERMS)
    below = any(t in lowered for t in _BELOW_TERMS)
    if above and not below:
        return Side.ABOVE
    if below and not above:
        return Side.BELOW
    return None


def parse_market(question: str, settle_date: date) -> MarketTerms | None:
    """Parse a question into terms, or return None if anything is ambiguous."""
    city = parse_city(question)
    if city is None:
        return None

    threshold_f = parse_threshold_f(question)
    if threshold_f is None:
        return None

    side = parse_side(question)
    if side is None:
        return None

    return MarketTerms(
        city=city,
        threshold_f=threshold_f,
        statistic=parse_statistic(question),
        side=side,
        settle_date=settle_date,
        timezone=CITIES[city]["tz"],
    )
