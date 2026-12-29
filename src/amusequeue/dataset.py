"""Build the training table and split it by time.

Run python -m amusequeue.dataset to see the sizes on your own data.
"""

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from amusequeue.backfill import read_samples
from amusequeue.config import Settings, load_settings
from amusequeue.features import FEATURE_NAMES, build_features, index_observations, wait_as_of
from amusequeue.normalize import rides_with_waits
from amusequeue.storage import make_storage

PARK_DAY_ENDS_HOUR = 4
TABLE_COLUMNS = [*FEATURE_NAMES, "ride_id", "slot_utc", "park_day", "target"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Dataset:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    ride_codes: dict[str, int]


def park_day(moment: datetime, timezone: str) -> date:
    """The park day a moment belongs to. It ends at 4 am, not midnight."""
    local = moment.astimezone(ZoneInfo(timezone))
    return (local - timedelta(hours=PARK_DAY_ENDS_HOUR)).date()


def split_days(days: list[date], train_days: int, val_days: int, test_days: int):
    """Take the last train_days days: the newest are test, then validation."""
    window = sorted(days)[-train_days:]
    if len(window) <= val_days + test_days:
        raise ValueError(f"Only {len(window)} complete days, not enough to split")
    test_start = len(window) - test_days
    val_start = test_start - val_days
    return window[:val_start], window[val_start:test_start], window[test_start:]


def build_table(index: dict, ride_codes: dict, days: set[date], settings: Settings) -> pd.DataFrame:
    """One row per ride, slot and horizon, for slots on the given park days.

    Rows without a current wait or a target are dropped. Missing lags are kept.
    """
    timezone = settings.park_timezone
    rows = []
    for ride_id in ride_codes:
        history = index.get(ride_id, ([], []))
        for slot, wait_now in zip(*history):
            if math.isnan(wait_now):
                continue
            day = park_day(slot, timezone)
            if day not in days:
                continue
            for minutes_ahead in settings.horizons:
                later = slot + timedelta(minutes=minutes_ahead)
                # The target is the wait at exactly that time: no older stand-in.
                target = wait_as_of(history, later, max_stale_minutes=0)
                # A target on another park day could fall in another split.
                if math.isnan(target) or park_day(later, timezone) != day:
                    continue
                features = build_features(
                    index,
                    ride_id,
                    slot,
                    minutes_ahead,
                    ride_codes=ride_codes,
                    timezone=timezone,
                    max_stale_minutes=settings.max_stale_minutes,
                )
                rows.append((*features, ride_id, slot, day, target))
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def make_dataset(observations: pd.DataFrame, settings: Settings, now: datetime) -> Dataset:
    """Split the complete park days before now into train, validation and test."""
    index = index_observations(observations.itertuples())
    today = park_day(now, settings.park_timezone)  # still going, so left out
    days_by_ride = {
        ride_id: [park_day(slot, settings.park_timezone) for slot in slots]
        for ride_id, (slots, _) in index.items()
    }
    complete = {day for days in days_by_ride.values() for day in days if day < today}
    train_days, val_days, test_days = split_days(
        list(complete), settings.train_days, settings.val_days, settings.test_days
    )

    # Choose the rides from training days only, so test data has no say.
    training = set(train_days)
    keep = rides_with_waits(
        (ride_id, wait)
        for ride_id, (_, waits) in index.items()
        for day, wait in zip(days_by_ride[ride_id], waits)
        if day in training
    )
    ride_codes = {ride_id: code for code, ride_id in enumerate(sorted(keep))}

    return Dataset(
        train=build_table(index, ride_codes, training, settings),
        val=build_table(index, ride_codes, set(val_days), settings),
        test=build_table(index, ride_codes, set(test_days), settings),
        ride_codes=ride_codes,
    )


def load_history(storage) -> pd.DataFrame:
    keys = storage.list_keys("history/")
    if not keys:
        raise RuntimeError("No history found. Run the backfill first.")
    return pd.concat([read_samples(storage, key) for key in keys], ignore_index=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()
    observations = load_history(make_storage(settings))
    data = make_dataset(observations, settings, datetime.now(ZoneInfo(settings.park_timezone)))

    print(f"Rides: {len(data.ride_codes)}")
    print(f"{'split':8}{'days':>5}  {'from':12}{'to':12}{'rows':>9}")
    for name, table in (("train", data.train), ("val", data.val), ("test", data.test)):
        days = table["park_day"]
        print(
            f"{name:8}{days.nunique():>5}  {days.min()!s:12}{days.max()!s:12}{len(table):>9}"
        )


if __name__ == "__main__":
    main()
