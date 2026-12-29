from datetime import date

import pandas as pd
import pytest

from amusequeue.baselines import HistoricalAverage, mae_by, persistence

ZONE = "America/Los_Angeles"


def table(*rows):
    """Rows of (ride, day of December, local hour, wait_now, target), 60 min ahead."""
    return pd.DataFrame(
        [
            {
                "ride_id": ride,
                "slot_utc": pd.Timestamp(2026, 12, day, hour - 1, tz=ZONE).tz_convert("UTC"),
                "park_day": date(2026, 12, day),
                "minutes_ahead": 60,
                "wait_now": now,
                "target": target,
            }
            for ride, day, hour, now, target in rows
        ]
    )


# December 7 and 14 are Mondays, December 8 is a Tuesday.
TRAIN = table(("a", 7, 12, 0, 10), ("a", 14, 12, 0, 30), ("a", 8, 12, 0, 50), ("a", 8, 15, 0, 90))


def test_persistence_repeats_the_current_wait():
    assert list(persistence(table(("a", 21, 12, 35, 99)))) == [35]


@pytest.mark.parametrize(
    "day, hour, expected",
    [
        (21, 12, 20),  # a Monday: the two Mondays at noon
        (23, 12, 30),  # no Wednesdays: every day at noon
        (23, 18, 45),  # nothing at 6 pm: the whole ride
    ],
)
def test_historical_average_and_its_fallbacks(day, hour, expected):
    model = HistoricalAverage(TRAIN, ZONE)

    assert list(model.predict(table(("a", day, hour, 0, 0)))) == [expected]


def test_test_targets_do_not_change_the_prediction():
    model = HistoricalAverage(TRAIN, ZONE)

    low = model.predict(table(("a", 21, 12, 0, 0)))
    high = model.predict(table(("a", 21, 12, 0, 999)))

    assert list(low) == list(high)


def test_mae_by_group_and_overall():
    test = table(("a", 21, 12, 10, 20), ("b", 21, 12, 30, 30), ("b", 21, 13, 40, 20))

    result = mae_by(test, {"persistence": persistence(test)}, "ride_id")

    assert result.loc["a", "persistence"] == 10
    assert result.loc["b", "persistence"] == 10
    assert result.loc["all", "rows"] == 3
