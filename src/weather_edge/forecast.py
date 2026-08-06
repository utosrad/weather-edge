"""Tomorrow.io forecast client.

The important detail is the day boundary. A "daily high" market settles on the
city's local calendar day, so the hourly series is bucketed in the city's
timezone rather than UTC. Bucketing Seoul on UTC boundaries mixes two different
days' temperatures into one high.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Protocol, Sequence
from zoneinfo import ZoneInfo

import requests

from weather_edge.markets import CITIES
from weather_edge.pricing import Forecast

API_URL = "https://api.tomorrow.io/v4/timelines"


class ForecastSource(Protocol):
    """Anything that can produce a daily forecast. Lets tests skip the network."""

    def daily(self, city: str, target: date, now: datetime) -> Forecast | None: ...


class ForecastError(RuntimeError):
    """Raised when a forecast cannot be produced for a requested city and day."""


def summarise(
    hourly: Sequence[tuple[datetime, float]],
    target: date,
    tz: ZoneInfo,
    now: datetime,
) -> Forecast:
    """Reduce an hourly series to the daily statistics, on local-day boundaries.

    Raises if the target day is not covered rather than silently falling back to
    whatever hours happen to be in the response, which would report a high drawn
    from a different day.
    """
    same_day = [temp for ts, temp in hourly if ts.astimezone(tz).date() == target]
    if not same_day:
        raise ForecastError(f"response contains no hours on {target} local time")

    end_local = datetime.combine(target, time.max, tzinfo=tz)
    lead_hours = max(0.0, (end_local - now).total_seconds() / 3600.0)

    return Forecast(
        high_f=max(same_day),
        low_f=min(same_day),
        mean_f=sum(same_day) / len(same_day),
        lead_time_hours=lead_hours,
    )


class TomorrowIO:
    """Live forecast source."""

    def __init__(self, api_key: str, session: requests.Session | None = None, timeout: int = 10):
        if not api_key:
            raise ValueError("api_key is required")
        self.api_key = api_key
        self.session = session or requests.Session()
        self.timeout = timeout

    def daily(self, city: str, target: date, now: datetime) -> Forecast | None:
        if city not in CITIES:
            raise ValueError(f"unknown city {city!r}; known: {sorted(CITIES)}")
        meta = CITIES[city]
        tz = ZoneInfo(meta["tz"])

        # Query the local day in full, padded so timezone offsets cannot clip it.
        start_local = datetime.combine(target, time.min, tzinfo=tz) - timedelta(hours=1)
        end_local = datetime.combine(target, time.max, tzinfo=tz) + timedelta(hours=1)

        params = {
            "location": f"{meta['lat']},{meta['lon']}",
            "fields": "temperature",
            "timesteps": "1h",
            "units": "imperial",
            "apikey": self.api_key,
            "startTime": start_local.astimezone(timezone.utc).isoformat(),
            "endTime": end_local.astimezone(timezone.utc).isoformat(),
        }

        try:
            response = self.session.get(API_URL, params=params, timeout=self.timeout)
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise ForecastError(f"Tomorrow.io request failed for {city}: {exc}") from exc

        hourly = _parse_intervals(payload)
        if not hourly:
            raise ForecastError(f"Tomorrow.io returned no intervals for {city}")

        return summarise(hourly, target, tz, now)


def _parse_intervals(payload: dict) -> list[tuple[datetime, float]]:
    timelines = payload.get("data", {}).get("timelines", [])
    if not timelines:
        return []

    out: list[tuple[datetime, float]] = []
    for interval in timelines[0].get("intervals", []):
        raw_time = interval.get("startTime")
        temp = interval.get("values", {}).get("temperature")
        if raw_time is None or temp is None:
            continue
        ts = datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
        out.append((ts, float(temp)))
    return out
