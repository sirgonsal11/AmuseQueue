"""Turn API responses into observations."""

from dataclasses import dataclass
from datetime import UTC, datetime

SLOT_MINUTES = 5
MAX_WAIT_MINUTES = 300


@dataclass(frozen=True)
class Observation:
    ride_id: str
    slot_utc: datetime
    status: str
    wait_minutes: int | None  # None means unknown. It is never filled with 0.
    source: str


def to_slot(moment: datetime) -> datetime:
    """Round down to a 5-minute mark, in UTC."""
    if moment.tzinfo is None:
        raise ValueError("moment needs a time zone")
    moment = moment.astimezone(UTC)
    minute = moment.minute - moment.minute % SLOT_MINUTES
    return moment.replace(minute=minute, second=0, microsecond=0)


def standby_wait(entity: dict) -> int | None:
    """The standby wait of an operating ride, or None."""
    if entity.get("status") != "OPERATING":
        return None
    standby = (entity.get("queue") or {}).get("STANDBY") or {}
    wait = standby.get("waitTime")
    if wait is None or wait > MAX_WAIT_MINUTES:
        return None
    return wait


def normalize_live(response: dict, fetched_at: datetime) -> list[Observation]:
    """One observation per attraction in a live response.

    The response has no time of its own, so the slot comes from when we fetched
    it. (An entry's lastUpdated is when it last changed, which may be hours ago.)
    """
    slot = to_slot(fetched_at)
    return [
        Observation(
            ride_id=entity["id"],
            slot_utc=slot,
            status=entity.get("status", "UNKNOWN"),
            wait_minutes=standby_wait(entity),
            source="live",
        )
        for entity in response["liveData"]
        if entity["entityType"] == "ATTRACTION"  # skips shows and restaurants
    ]
