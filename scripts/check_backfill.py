"""Local helper: compare backfill samples with the API's raw change rows.

Usage: python scripts/check_backfill.py YYYY-MM-DD ["Ride name" ...]

Fetches that day's history again, without the backfill's code, and checks that
every sample matches the latest raw change at or before its time.
"""

import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from api_get import get
from run_local import load_env_file

import os

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RIDES = ["Space Mountain", "Big Thunder Mountain Railroad", "Jungle Cruise"]


def expected_wait(row: dict):
    wait = ((row.get("queue") or {}).get("STANDBY") or {}).get("waitTime")
    if row["status"] != "OPERATING" or wait is None or wait > 300:
        return None
    return wait


def main() -> None:
    load_env_file(ROOT / ".env")
    park_id = os.environ["PARK_ID"]
    zone = ZoneInfo(os.environ["PARK_TIMEZONE"])
    day = date.fromisoformat(sys.argv[1])
    names = sys.argv[2:] or DEFAULT_RIDES

    # The next day too, in case the park closed after midnight.
    raw = {}
    for d in (day, day + timedelta(days=1)):
        response = get(f"/v1/entity/{park_id}/history", {"date": d.isoformat()})
        response.raise_for_status()
        for entity in response.json()["entities"]:
            if entity["name"] in names:
                ride = raw.setdefault(entity["name"], {"id": entity["id"], "rows": []})
                ride["rows"] += entity["history"]

    files = (ROOT / os.environ.get("DATA_DIR", "data") / "history").glob("*/samples.parquet")
    samples = pd.concat([pd.read_parquet(f) for f in files])
    start = datetime(day.year, day.month, day.day, 4, tzinfo=zone)
    samples = samples[(samples.slot_utc >= start) & (samples.slot_utc < start + timedelta(days=1))]

    for name in names:
        if name not in raw:
            sys.exit(f"No ride named {name!r} on {day}")
        rows = sorted(raw[name]["rows"], key=lambda r: r["time"])
        ride = samples[samples.ride_id == raw[name]["id"]].sort_values("slot_utc")
        wrong = 0
        for sample in ride.itertuples():
            latest = [r for r in rows if datetime.fromisoformat(r["time"]) <= sample.slot_utc][-1]
            wait = None if pd.isna(sample.wait_minutes) else int(sample.wait_minutes)
            wrong += (sample.status, wait) != (latest["status"], expected_wait(latest))

        print(f"\n{name}: {len(ride)} samples on {day}, {wrong} disagree with the raw rows")

        print("  first raw changes (park time)        first samples")
        first = ride.head(8)
        changes = [
            r for r in rows
            if datetime.fromisoformat(r["time"]) >= start
        ][:8]
        for i in range(8):
            left = right = ""
            if i < len(changes):
                r = changes[i]
                local = datetime.fromisoformat(r["time"]).astimezone(zone)
                left = f"{local:%H:%M:%S} {r['status']:10} {expected_wait(r)}"
            if i < len(first):
                s = first.iloc[i]
                wait = None if pd.isna(s.wait_minutes) else int(s.wait_minutes)
                right = f"{s.slot_utc.astimezone(zone):%H:%M} {s.status:10} {wait}"
            print(f"  {left:36} {right}")


if __name__ == "__main__":
    main()
