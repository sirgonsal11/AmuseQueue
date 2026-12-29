"""Local helper: check the quality of the backfilled data.

Usage: python scripts/data_report.py ["Ride name" ...]

Prints a summary and writes plots of three rides to data/report/report.html.
"""

import html
import io
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from amusequeue.backfill import park_hours, read_samples
from amusequeue.config import load_settings
from amusequeue.normalize import rides_with_waits
from amusequeue.storage import make_storage
from amusequeue.themeparks_client import ThemeParksClient
from run_local import load_env_file

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RIDES = ["Space Mountain", "Big Thunder Mountain Railroad", "Jungle Cruise"]
DAY_START = 4  # a park day starts at 4 am


def ride_names(storage) -> dict[str, str]:
    """Names come from the newest live snapshot."""
    keys = storage.list_keys("raw/live/")
    if not keys:
        sys.exit("Run the collector once first: ride names come from a snapshot")
    live = json.loads(storage.get_bytes(keys[-1]))
    return {e["id"]: e["name"] for e in live["liveData"]}


def snapshot_gaps(storage) -> list[tuple[datetime, datetime]]:
    """Places where live snapshots are more than 7 minutes apart (UTC)."""
    times = [
        datetime.strptime(key, "raw/live/date=%Y-%m-%d/%H%M%S.json")
        for key in storage.list_keys("raw/live/")
    ]
    return [(a, b) for a, b in zip(times, times[1:]) if b - a > timedelta(minutes=7)]


def chart(points: list[tuple[float, float | None, str]], x_ticks, x_max: float, step: float) -> str:
    """A line chart as SVG. The line breaks where a value or a slot is missing."""
    width, height, left, bottom = 960, 220, 40, 24
    top_value = max([y for _, y, _ in points if y is not None], default=0)
    top_value = max(30, (int(top_value) // 30 + 1) * 30)

    def sx(x):
        return left + x / x_max * (width - left - 8)

    def sy(y):
        return 8 + (1 - y / top_value) * (height - bottom - 8)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img">']
    for value in range(0, top_value + 1, top_value // 3):
        parts.append(
            f'<line class="grid" x1="{left}" x2="{width - 8}" y1="{sy(value):.1f}" y2="{sy(value):.1f}"/>'
            f'<text x="{left - 6}" y="{sy(value) + 4:.1f}" text-anchor="end">{value}</text>'
        )
    for x, label in x_ticks:
        parts.append(f'<text x="{sx(x):.1f}" y="{height - 6}" text-anchor="middle">{label}</text>')

    path, previous = [], None
    for x, y, _ in points:
        if y is None:
            previous = None
            continue
        joined = previous is not None and x - previous <= step * 1.5
        path.append(f"{'L' if joined else 'M'}{sx(x):.1f} {sy(y):.1f}")
        previous = x
    parts.append(f'<path class="line" d="{" ".join(path)}"/>')
    # Invisible dots that show the value when the mouse is over them.
    parts += [
        f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3"><title>{label}: {y:.0f} min</title></circle>'
        for x, y, label in points
        if y is not None
    ]
    parts.append("</svg>")
    return "".join(parts)


def ride_plots(name: str, ride: pd.DataFrame, first_day) -> str:
    ride = ride.sort_values("slot_utc")

    month, month_ticks = [], []
    for row in ride.itertuples():
        offset = (row.park_day - first_day).days + (row.minutes / 60 - DAY_START) / 24
        wait = None if pd.isna(row.wait_minutes) else float(row.wait_minutes)
        month.append((offset, wait, f"{row.local:%b %d %H:%M}"))
    days = (ride["park_day"].max() - first_day).days + 1
    for n in range(0, days, 7):
        month_ticks.append((n + 0.5, f"{first_day + timedelta(days=n):%b %d}"))

    # groupby().mean() leaves empty waits out; they are never counted as 0.
    average = ride.groupby("minutes")["wait_minutes"].mean().dropna()
    start = DAY_START * 60
    profile = [
        (minute - start, float(value), f"{minute // 60 % 24:02}:{minute % 60:02}")
        for minute, value in average.items()
    ]
    day_ticks = [((hour - DAY_START) * 60, f"{hour % 24:02}:00") for hour in range(6, 28, 2)]

    return (
        f"<h2>{html.escape(name)}</h2>"
        f"<h3>Posted wait in minutes, every park day</h3>{chart(month, month_ticks, days, 5 / 1440)}"
        f"<h3>Average wait in minutes by park time of day</h3>{chart(profile, day_ticks, 24 * 60, 5)}"
    )


PAGE = """<!doctype html>
<meta charset="utf-8">
<title>AmuseQueue data report</title>
<style>
body {{ font: 14px system-ui, sans-serif; background: #fcfcfb; color: #0b0b0b; max-width: 960px; margin: 24px auto; padding: 0 16px; }}
h3 {{ font-weight: 500; color: #52514e; margin-bottom: 4px; }}
svg {{ width: 100%; height: auto; }}
text {{ font-size: 12px; fill: #52514e; }}
.grid {{ stroke: #e4e3df; }}
.line {{ fill: none; stroke: #2a78d6; stroke-width: 1.5; stroke-linejoin: round; }}
circle {{ fill: #2a78d6; opacity: 0; }}
circle:hover {{ opacity: 1; }}
</style>
<h1>Data report, {first} to {last}</h1>
<p>Park time. Breaks in a line mean no wait: the park or ride was closed, or none was posted.</p>
{body}
"""


def main() -> None:
    load_env_file(ROOT / ".env")
    os.chdir(ROOT)
    settings = load_settings()
    storage = make_storage(settings)
    zone = ZoneInfo(settings.park_timezone)

    keys = storage.list_keys("history/")
    if not keys:
        sys.exit("No history yet. Run the backfill first.")
    samples = pd.concat([read_samples(storage, key) for key in keys], ignore_index=True)
    samples["local"] = samples["slot_utc"].dt.tz_convert(zone)
    samples["park_day"] = (samples["local"] - pd.Timedelta(hours=DAY_START)).dt.date
    # Minutes since the park day's midnight; after midnight counts past 24:00.
    minutes = samples["local"].dt.hour * 60 + samples["local"].dt.minute
    samples["minutes"] = minutes.where(minutes >= DAY_START * 60, minutes + 24 * 60)

    names = ride_names(storage)
    days = sorted(samples["park_day"].unique())
    posted = samples.dropna(subset=["wait_minutes"])
    keep = rides_with_waits(zip(posted["ride_id"], posted["wait_minutes"]))

    print(f"Date range: {days[0]} to {days[-1]} ({len(days)} park days)")
    print(f"Samples: {len(samples)}, attractions: {samples.ride_id.nunique()}, kept: {len(keep)}")
    calendar = {days[0] + timedelta(days=n) for n in range((days[-1] - days[0]).days + 1)}
    print(f"Park days with no data at all: {sorted(map(str, calendar - set(days))) or 'none'}")

    print(f"\n{'ride':52}{'rows':>6}{'days':>5}{'missing':>9}")
    per_ride = samples.groupby("ride_id").agg(
        rows=("slot_utc", "size"),
        days=("park_day", "nunique"),
        missing=("wait_minutes", lambda w: w.isna().mean()),
    )
    for ride_id, row in per_ride.sort_values("missing").iterrows():
        note = "" if ride_id in keep else "  EXCLUDED: never a wait above 0"
        print(
            f"{names.get(ride_id, ride_id)[:51]:52}{int(row['rows']):>6}{int(row['days']):>5}"
            f"{row['missing']:>9.0%}{note}"
        )

    # Gaps: 5-minute slots, between a day's first and last, with no ride at all.
    print("\nGaps in history:")
    gaps = 0
    for day, rows in samples.groupby("park_day"):
        slots = rows["slot_utc"]
        expected = int((slots.max() - slots.min()) / pd.Timedelta(minutes=5)) + 1
        if expected != slots.nunique():
            gaps += 1
            print(f"  {day}: {expected - slots.nunique()} empty slots")
    if not gaps:
        print("  none")
    live_gaps = snapshot_gaps(storage)
    print(f"Gaps in live snapshots (UTC): {len(live_gaps)}")
    for before, after in live_gaps[-10:]:
        print(f"  {before:%b %d %H:%M} to {after:%b %d %H:%M}")

    client = ThemeParksClient(settings.themeparks_api_key)
    schedule = []
    for year, month in sorted({(d.year, d.month) for d in days}):
        schedule += json.loads(client.get_schedule(settings.park_id, year, month))["schedule"]

    print("\nPosted waits against park hours (park time):")
    print(f"  {'day':12}{'open':>6}{'close':>7}{'first wait':>12}{'last wait':>11}")
    for day in days:
        hours = park_hours(schedule, day)
        waits = posted[(posted.park_day == day) & (posted.wait_minutes > 0)]["local"]
        if hours is None or waits.empty:
            print(f"  {day}  no hours or no waits")
            continue
        opening, closing = (moment.astimezone(zone) for moment in hours)
        print(
            f"  {day!s:12}{opening:%H:%M}  {closing:%H:%M}"
            f"       {waits.min():%H:%M}      {waits.max():%H:%M}"
        )

    # The samples stop at closing by design, so also look at the raw changes:
    # when did rides really switch to CLOSED on the last day?
    day = days[-1]
    closed_at = []
    for d in (day, day + timedelta(days=1)):
        history = json.loads(client.get_history(settings.park_id, d.isoformat()))
        for entity in history["entities"]:
            for row in entity["history"]:
                moment = datetime.fromisoformat(row["time"]).astimezone(zone)
                evening = (moment - timedelta(hours=DAY_START)).date() == day and (
                    moment.hour >= 18 or moment.hour < DAY_START
                )
                if entity["id"] in keep and row["status"] == "CLOSED" and evening:
                    closed_at.append(moment)
    if closed_at:
        middle = sorted(closed_at)[len(closed_at) // 2]
        print(f"\nRaw data, {day}: rides typically switched to CLOSED at {middle:%H:%M}")

    wanted = sys.argv[1:] or DEFAULT_RIDES
    ids = {name: ride_id for ride_id, name in names.items()}
    unknown = [name for name in wanted if name not in ids]
    if unknown:
        sys.exit(f"Unknown ride: {', '.join(unknown)}")
    body = "".join(
        ride_plots(name, samples[samples.ride_id == ids[name]], days[0]) for name in wanted
    )
    out = Path(settings.data_dir) / "report" / "report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.format(first=days[0], last=days[-1], body=body), encoding="utf-8")
    print(f"\nPlots: {out.resolve()}")


if __name__ == "__main__":
    main()
