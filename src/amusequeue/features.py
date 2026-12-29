"""Build the model inputs, shared by training and serving.

Both call build_features(), so the model is always asked questions in the same
form it learned from.
"""

import math
from bisect import bisect_right
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

LAGS = (15, 30, 45, 60)
FEATURE_NAMES = (
    "ride_code",
    "day_of_week",
    "minute_of_day",
    "wait_now",
    "wait_15",
    "wait_30",
    "wait_45",
    "wait_60",
    "minutes_ahead",
)


def index_observations(observations) -> dict[str, tuple[list, list]]:
    """Sort observations by ride and time, so lookups are fast.

    observations is any series of objects with ride_id, slot_utc, wait_minutes
    and source. Returns {ride_id: (slots, waits)}.
    """
    rides: dict[str, dict] = {}
    for o in observations:
        slots = rides.setdefault(o.ride_id, {})
        # Where live and backfill cover the same slot, keep live.
        if o.slot_utc not in slots or o.source == "live":
            wait = math.nan if pd.isna(o.wait_minutes) else float(o.wait_minutes)
            slots[o.slot_utc] = wait
    return {
        ride_id: (ordered := sorted(slots), [slots[slot] for slot in ordered])
        for ride_id, slots in rides.items()
    }


def wait_as_of(history: tuple[list, list], moment: datetime, max_stale_minutes: int) -> float:
    """The latest wait at or before moment, or NaN if there is none fresh enough.

    A closed ride's newest observation has no wait, and that is the answer: an
    older number is not used in its place.
    """
    slots, waits = history
    latest = bisect_right(slots, moment) - 1  # never looks past moment
    if latest < 0 or moment - slots[latest] > timedelta(minutes=max_stale_minutes):
        return math.nan
    return waits[latest]


def build_features(
    index: dict,
    ride_id: str,
    current_slot: datetime,
    minutes_ahead: int,
    *,
    ride_codes: dict[str, int],
    timezone: str,
    max_stale_minutes: int = 10,
) -> list[float]:
    """The nine features, in FEATURE_NAMES order. NaN means unknown.

    index comes from index_observations(). ride_codes turns a ride ID into the
    number the model knows it by.
    """
    history = index.get(ride_id, ([], []))
    local = current_slot.astimezone(ZoneInfo(timezone))
    waits = [
        wait_as_of(history, current_slot - timedelta(minutes=lag), max_stale_minutes)
        for lag in (0, *LAGS)
    ]
    return [
        ride_codes[ride_id],
        local.weekday(),  # Monday is 0
        local.hour * 60 + local.minute,
        *waits,
        minutes_ahead,
    ]
