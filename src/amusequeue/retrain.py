"""Weekly retraining job.

Run it with: python -m amusequeue.retrain

It fetches missing history, cleans complete days into observations/, trains a
candidate model and makes it current only if it does better on the test days.
current.json is written last, so a run that fails leaves it unchanged.
"""

import io
import json
import logging
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from themeparks import RetryConfig, ThemeParks

from amusequeue import registry
from amusequeue.backfill import COLUMNS, backfill, read_samples
from amusequeue.baselines import HistoricalAverage, mae_by, persistence
from amusequeue.config import Settings, load_settings
from amusequeue.dataset import PARK_DAY_ENDS_HOUR, Dataset, make_dataset, park_day
from amusequeue.normalize import normalize_live
from amusequeue.storage import make_storage
from amusequeue.train import predict, train_model

REFETCH_DAYS = 7  # recent days are fetched again, in case one was only partly saved

log = logging.getLogger(__name__)


def observations_key(day: date) -> str:
    return f"observations/date={day:%Y-%m-%d}.parquet"


def key_date(key: str) -> date:
    """The UTC date in a key such as raw/live/date=2026-12-28/120000.json."""
    return date.fromisoformat(key.split("date=")[1][:10])


def recent_keys(storage, prefix: str, since: date) -> list[str]:
    return [key for key in storage.list_keys(prefix) if key_date(key) >= since]


def fetch_missing_history(settings: Settings, api, storage, today: date) -> None:
    """Backfill far enough to cover every park day that has no history."""
    wanted = [today - timedelta(days=n) for n in range(1, settings.train_days + 1)]
    have = set()
    for key in recent_keys(storage, "history/", min(wanted) - timedelta(days=1)):
        slots = read_samples(storage, key)["slot_utc"]
        have |= {park_day(slot, settings.park_timezone) for slot in slots}

    oldest_missing = max(((today - day).days for day in wanted if day not in have), default=0)
    days = min(settings.train_days, max(oldest_missing, REFETCH_DAYS))
    backfill(replace(settings, train_days=days), api, storage, today)


def live_observations(storage, since: date, before: datetime) -> pd.DataFrame:
    """Observations from the collector's snapshots."""
    rows = []
    for key in recent_keys(storage, "raw/live/", since):
        clock = key.rsplit("/", 1)[1].removesuffix(".json")
        fetched_at = datetime.combine(
            key_date(key), datetime.strptime(clock, "%H%M%S").time(), UTC
        )
        if fetched_at < before:
            response = json.loads(storage.get_bytes(key))
            rows += normalize_live(response, fetched_at)
    return pd.DataFrame(rows, columns=COLUMNS)


def clean(storage, settings: Settings, today: date) -> pd.DataFrame:
    """Combine history and live data for finished park days and save them.

    Where both cover the same ride and slot, the live row is kept.
    """
    zone = ZoneInfo(settings.park_timezone)
    end = datetime.combine(today, time(PARK_DAY_ENDS_HOUR), zone).astimezone(UTC)
    since = today - timedelta(days=settings.train_days + 1)

    frames = [read_samples(storage, key) for key in recent_keys(storage, "history/", since)]
    frames.append(live_observations(storage, since, end))
    types = {"ride_id": "str", "slot_utc": "datetime64[us, UTC]", "status": "str",
             "wait_minutes": "Int16", "source": "str"}
    rows = pd.concat([f.astype(types) for f in frames if not f.empty], ignore_index=True)
    # Live rows come last, so keep="last" prefers them.
    rows = rows[rows["slot_utc"] < end].drop_duplicates(["ride_id", "slot_utc"], keep="last")
    rows = rows.sort_values(["ride_id", "slot_utc"], ignore_index=True)

    for day, group in rows.groupby(rows["slot_utc"].dt.date):
        buffer = io.BytesIO()
        group.to_parquet(buffer, index=False)
        storage.put_bytes(observations_key(day), buffer.getvalue())
    return rows


def predict_current(model, meta: dict, table: pd.DataFrame) -> pd.Series:
    """Score the current model, which may number the rides differently."""
    codes = table["ride_id"].map(meta["ride_codes"])  # empty for a ride it never saw
    return predict(model, table.assign(ride_code=codes.astype(float)))


def decide(scores: dict, current_train_end: str | None, test_start: date) -> tuple[bool, str]:
    """Whether to promote the candidate, and why. Scores are mean absolute errors."""
    candidate = scores["candidate"]["all"]
    if current_train_end is not None and date.fromisoformat(current_train_end) >= test_start:
        return False, (
            f"Unfair comparison: the current model learned from data up to {current_train_end}, "
            f"and the test days start {test_start}. Keeping the current model."
        )
    if candidate >= scores["persistence"]["all"]:
        return False, "The candidate does not beat persistence."
    if current_train_end is None:
        return True, "No current model, and the candidate beats persistence."
    if candidate >= scores["current"]["all"]:
        return False, "The candidate does not beat the current model."
    return True, "The candidate beats the current model and persistence."


def score(data: Dataset, predictions: dict[str, pd.Series]) -> dict:
    """{method: {"15": error, ..., "all": error}}"""
    table = mae_by(data.test, predictions, "minutes_ahead")
    return {
        method: {str(horizon): float(error) for horizon, error in table[method].items()}
        for method in predictions
    }


def retrain(settings: Settings, api, storage, now: datetime) -> dict:
    """Run the whole job and return what was written to the log."""
    today = park_day(now, settings.park_timezone)  # still going, so not used
    fetch_missing_history(settings, api, storage, today)
    data = make_dataset(clean(storage, settings, today), settings, now)
    if data.train.empty or data.val.empty or data.test.empty:
        raise RuntimeError("Not enough data to train, validate and test")

    model = train_model(data.train, data.val)
    predictions = {
        "candidate": predict(model, data.test),
        "persistence": persistence(data.test),
        "historical": HistoricalAverage(data.train, settings.park_timezone).predict(data.test),
    }
    previous = registry.current_version(storage)
    train_end = None
    if previous is not None:
        current, meta = registry.load_model(storage, previous)
        predictions["current"] = predict_current(current, meta, data.test)
        train_end = meta["train_end"]

    scores = score(data, predictions)
    test_start = data.test["park_day"].min()
    promoted, reason = decide(scores, train_end, test_start)

    # Every candidate is kept, promoted or not.
    version = registry.save_model(storage, model, data, settings, scores, now=now)
    record = {
        "version": version,
        "previous_version": previous,
        "promoted": promoted,
        "reason": reason,
        "test_from": test_start.isoformat(),
        "test_to": data.test["park_day"].max().isoformat(),
        "test_rows": len(data.test),
        "scores": scores,
    }
    storage.put_bytes(f"logs/retrain/{version}.json", json.dumps(record, indent=2).encode())
    # Last, so that any failure above leaves the current model in place.
    if promoted:
        registry.set_current(storage, version)
    return record


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = load_settings()
    with ThemeParks(
        api_key=settings.themeparks_api_key,
        timeout=60,
        retry=RetryConfig(max_retry_after=3600),
    ) as api:
        record = retrain(settings, api, make_storage(settings), datetime.now(UTC))

    print(f"\nTest days {record['test_from']} to {record['test_to']}, "
          f"{record['test_rows']:,} rows (holiday period)")
    print("Mean absolute error in minutes, by horizon")
    print(pd.DataFrame(record["scores"]).round(2).to_string())
    print(f"\nCandidate {record['version']}: "
          f"{'PROMOTED' if record['promoted'] else 'not promoted'}. {record['reason']}")


if __name__ == "__main__":
    main()
