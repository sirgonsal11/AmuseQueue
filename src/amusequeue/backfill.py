"""Fetch past wait times and save them as 5-minute samples.

The API's history has one row per change. For each park day this asks, every
5 minutes from opening to closing, "what was the latest change by now?"

Run it with: python -m amusequeue.backfill
"""

import io
import logging
from bisect import bisect_right
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from themeparks import APIError, RetryConfig, ThemeParks

from amusequeue.config import Settings, load_settings
from amusequeue.normalize import SLOT_MINUTES, standby_wait, to_slot
from amusequeue.storage import make_storage

PARK_DAY_START = time(4, 0)  # a park day ends at 4 am, so late closings fit
SLOT = timedelta(minutes=SLOT_MINUTES)
COLUMNS = ["ride_id", "slot_utc", "status", "wait_minutes", "source"]

log = logging.getLogger(__name__)


def samples_key(day: date) -> str:
    return f"history/date={day:%Y-%m-%d}/samples.parquet"


def park_hours(schedule: list[dict], day: date) -> tuple[datetime, datetime] | None:
    """First opening (early entry counts) and park closing, or None if closed."""
    entries = [e for e in schedule if e["date"] == day.isoformat()]
    closings = [
        datetime.fromisoformat(e["closingTime"]) for e in entries if e["type"] == "OPERATING"
    ]
    if not closings:
        return None
    opening = min(datetime.fromisoformat(e["openingTime"]) for e in entries)
    return opening, max(closings)


def ride_changes(histories: list[dict]) -> dict[str, list[tuple[datetime, dict]]]:
    """Every ride's changes from several history responses, oldest first."""
    changes: dict[str, list[tuple[datetime, dict]]] = {}
    for history in histories:
        for entity in history["entities"]:
            if entity["entityType"] != "ATTRACTION":
                continue
            # entity["opening"], the state at midnight, is skipped on purpose:
            # using it would carry yesterday's value overnight.
            changes.setdefault(entity["id"], []).extend(
                (datetime.fromisoformat(row["time"]), row) for row in entity["history"]
            )
    for rows in changes.values():
        rows.sort(key=lambda pair: pair[0])
    return changes


def build_samples(
    histories: list[dict],
    schedule: list[dict],
    days: list[date],
    timezone: str,
) -> pd.DataFrame:
    """Expand changes into samples for the given park days.

    A closed or down ride gets a sample with an empty wait, like the live data.
    A ride with no change yet that park day gets no sample.
    """
    zone = ZoneInfo(timezone)
    changes = ride_changes(histories)
    samples = []
    for day in days:
        hours = park_hours(schedule, day)
        if hours is None:
            continue
        opening, closing = hours
        day_start = datetime.combine(day, PARK_DAY_START, zone)
        first_slot = to_slot(opening)
        if first_slot < opening:
            first_slot += SLOT

        for ride_id, rows in changes.items():
            times = [moment for moment, _ in rows]
            oldest = bisect_right(times, day_start)  # nothing from before today
            slot = first_slot
            while slot < closing:
                latest = bisect_right(times, slot) - 1
                if latest >= oldest:
                    row = rows[latest][1]
                    samples.append(
                        (ride_id, slot, row["status"], standby_wait(row), "backfill")
                    )
                slot += SLOT

    frame = pd.DataFrame(samples, columns=COLUMNS)
    return frame.astype(
        {"ride_id": "str", "slot_utc": "datetime64[us, UTC]", "status": "str",
         "wait_minutes": "Int16", "source": "str"}
    )


def read_samples(storage, key: str) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(storage.get_bytes(key)))


def save_samples(storage, samples: pd.DataFrame) -> int:
    """Merge into one file per UTC date, keeping one row per ride and slot."""
    saved = 0
    for day, rows in samples.groupby(samples["slot_utc"].dt.date):
        key = samples_key(day)
        if storage.exists(key):
            rows = pd.concat([read_samples(storage, key), rows])
        rows = rows.drop_duplicates(["ride_id", "slot_utc"], keep="last")
        rows = rows.sort_values(["ride_id", "slot_utc"], ignore_index=True)
        buffer = io.BytesIO()
        rows.to_parquet(buffer, index=False)
        storage.put_bytes(key, buffer.getvalue())
        saved += len(rows)
    return saved


def fetch(api, park_id: str, today: date, train_days: int) -> tuple[list, list, list]:
    """Get the history and schedule. Returns (histories, schedule, park days)."""
    histories, days = [], []
    # Today is fetched too, for closings after midnight, but it is not finished,
    # so it is not one of the park days we sample.
    for day in (today - timedelta(days=n) for n in range(train_days, -1, -1)):
        try:
            response = api.raw.get_entity_history(park_id, date=day.isoformat())
        except APIError as error:
            if error.status == 403 and "HISTORY_WINDOW_EXCEEDED" in str(error.body):
                log.warning("Skipping %s: older than this key can see", day)
                continue
            raise
        history = response.model_dump(mode="json", by_alias=True)
        if history["next"]:
            raise RuntimeError(f"History for {day} has more pages, which are not handled")
        histories.append(history)
        if day < today:
            days.append(day)

    schedule = []
    for year, month in sorted({(day.year, day.month) for day in days}):
        response = api.raw.get_entity_schedule_month(park_id, year, month)
        schedule += response.model_dump(mode="json", by_alias=True)["schedule"]
    return histories, schedule, days


def backfill(settings: Settings, api, storage, today: date) -> dict:
    histories, schedule, days = fetch(api, settings.park_id, today, settings.train_days)
    samples = build_samples(histories, schedule, days, settings.park_timezone)
    if samples.empty:
        raise RuntimeError("The backfill produced no samples")
    save_samples(storage, samples)

    hours = [park_hours(schedule, day) for day in days]
    zone = ZoneInfo(settings.park_timezone)
    sampled = {moment.astimezone(zone).date() for moment in samples["slot_utc"] - timedelta(hours=4)}
    summary = {
        "park_days": len(sampled),
        "asked_days": settings.train_days,
        "days_without_hours": sum(h is None for h in hours),
        "samples": len(samples),
    }
    log.info("Backfill done: %s", summary)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # Stops here with a clear message if the API key is missing. Without one,
    # the API would give only 7 days and the run would still look successful.
    settings = load_settings()
    today = datetime.now(UTC).astimezone(ZoneInfo(settings.park_timezone)).date()
    # A history limit can ask for a wait of up to an hour.
    with ThemeParks(
        api_key=settings.themeparks_api_key,
        timeout=60,
        retry=RetryConfig(max_retry_after=3600),
    ) as api:
        backfill(settings, api, make_storage(settings), today)


if __name__ == "__main__":
    main()
