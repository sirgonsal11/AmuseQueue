"""Simple forecasts to compare the model against.

Run python -m amusequeue.baselines to score them on the test days.
"""

import json
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from amusequeue.config import load_settings
from amusequeue.dataset import load_history, make_dataset
from amusequeue.storage import make_storage


def persistence(table: pd.DataFrame) -> pd.Series:
    """The wait will stay what it is now."""
    return table["wait_now"]


def target_keys(table: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """The ride, weekday and time of day that each row is forecasting."""
    target = table["slot_utc"] + pd.to_timedelta(table["minutes_ahead"], unit="min")
    local = target.dt.tz_convert(timezone)
    return pd.DataFrame(
        {
            "ride_id": table["ride_id"],
            # The park day's weekday, so 12:30 am still counts as the night before.
            "weekday": pd.to_datetime(table["park_day"]).dt.day_of_week,
            "minute": local.dt.hour * 60 + local.dt.minute,
            "target_utc": target,
        },
        index=table.index,
    )


class HistoricalAverage:
    """The usual wait for this ride, weekday and time, from training days only.

    If that combination never happened, fall back to the ride at that time on
    any weekday, then to the ride's overall average.
    """

    LEVELS = (["ride_id", "weekday", "minute"], ["ride_id", "minute"], ["ride_id"])

    def __init__(self, train: pd.DataFrame, timezone: str):
        self.timezone = timezone
        seen = target_keys(train, timezone).assign(wait=train["target"])
        # The same moment is a target for several horizons: count it once.
        seen = seen.drop_duplicates(["ride_id", "target_utc"])
        self.averages = [seen.groupby(level)["wait"].mean() for level in self.LEVELS]

    def predict(self, table: pd.DataFrame) -> pd.Series:
        keys = target_keys(table, self.timezone)
        result = pd.Series(float("nan"), index=table.index)
        for level, average in zip(self.LEVELS, self.averages):
            found = keys.join(average, on=level)["wait"]
            result = result.fillna(found)
        return result


def mae_by(table: pd.DataFrame, predictions: dict[str, pd.Series], column: str) -> pd.DataFrame:
    """Mean absolute error of each method, grouped by one column of the table.

    Every method is scored on the same rows. The last row covers all of them.
    """
    errors = pd.DataFrame(
        {name: (prediction - table["target"]).abs() for name, prediction in predictions.items()}
    )
    if errors.isna().any().any():
        raise ValueError("A method has no prediction for some rows")
    result = errors.groupby(table[column]).mean()
    result["rows"] = table.groupby(column).size()
    result.loc["all"] = [*errors.mean(), len(table)]
    return result.astype({"rows": int})


def date_range(table: pd.DataFrame) -> str:
    return f"{table['park_day'].min()} to {table['park_day'].max()}, {len(table):,} rows"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()
    storage = make_storage(settings)
    observations = load_history(storage)
    data = make_dataset(observations, settings, datetime.now(ZoneInfo(settings.park_timezone)))

    test = data.test
    predictions = {
        "persistence": persistence(test),
        "historical": HistoricalAverage(data.train, settings.park_timezone).predict(test),
    }
    print(f"Training: {date_range(data.train)}")
    print(f"Test:     {date_range(test)}")
    print("\nMean absolute error in minutes, by horizon (holiday period)")
    print(mae_by(test, predictions, "minutes_ahead").round(2).to_string())

    by_ride = mae_by(test, predictions, "ride_id")
    keys = storage.list_keys("raw/live/")
    if keys:  # ride names come from a snapshot
        entries = json.loads(storage.get_bytes(keys[-1]))["liveData"]
        by_ride = by_ride.rename(index={e["id"]: e["name"][:45] for e in entries})
    print("\nMean absolute error in minutes, by ride")
    print(by_ride.round(2).to_string())


if __name__ == "__main__":
    main()
