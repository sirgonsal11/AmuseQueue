"""Fetch one live snapshot and save it.

Lambda calls handler(). From a terminal: python -m amusequeue.collector
Keep the imports light (no pandas or LightGBM) so Lambda starts quickly.
"""

import json
import logging
from datetime import UTC, datetime

from amusequeue.config import load_settings
from amusequeue.normalize import normalize_live
from amusequeue.storage import make_storage
from amusequeue.themeparks_client import ThemeParksClient

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)  # Lambda hides INFO messages otherwise


def snapshot_key(fetched_at: datetime) -> str:
    return f"raw/live/date={fetched_at:%Y-%m-%d}/{fetched_at:%H%M%S}.json"


def snapshot_time(key: str) -> datetime:
    """When the snapshot saved under this key was fetched."""
    return datetime.strptime(key, "raw/live/date=%Y-%m-%d/%H%M%S.json").replace(tzinfo=UTC)


def collect(client, storage, park_id: str, fetched_at: datetime) -> dict:
    """Fetch once, save the untouched response and report what was saved."""
    body = client.get_live(park_id)
    key = snapshot_key(fetched_at)
    # Save before reading it, so a surprising response is kept for a closer look.
    storage.put_bytes(key, body)
    rides = len(normalize_live(json.loads(body), fetched_at))
    log.info("Saved %s with %s rides", key, rides)
    return {"key": key, "rides": rides}


def handler(event, context) -> dict:
    """Entry point for Lambda. Errors are not caught, so they show in the logs."""
    settings = load_settings()
    return collect(
        client=ThemeParksClient(settings.themeparks_api_key),
        storage=make_storage(settings),
        park_id=settings.park_id,
        fetched_at=datetime.now(UTC),
    )


if __name__ == "__main__":
    logging.basicConfig(format="%(levelname)s %(message)s")
    handler(None, None)
