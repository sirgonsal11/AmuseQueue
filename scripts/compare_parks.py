"""Local helper: compare parks by their last 30 days of standby waits.

Usage: python scripts/compare_parks.py FIRST_DATE LAST_DATE
"""

import statistics
import sys

from api_get import get

PARKS = {
    "Magic Kingdom": "75ea578a-adc8-4116-a54d-dccb60765ef9",
    "EPCOT": "47f90d2c-e191-4239-a466-5892ef59a88b",
    "Hollywood Studios": "288747d1-8b4f-4a64-867e-ea7c9b27bad8",
    "Disneyland": "7340550b-c14d-4def-80bb-acdb51d49a66",
    "California Adventure": "832fcd51-ea19-4e77-85c7-75d5843b127c",
    "Universal Studios Florida": "eb3f4560-2383-4a36-9152-6b3e5ed6bc57",
    "Islands of Adventure": "267615cc-8943-4c2a-ae2c-5da728ca591f",
    "Epic Universe": "12dbb85b-265f-44e6-bccf-f1faa17211fc",
    "Universal Hollywood": "bc4005c5-8c7e-41d7-b349-cdddf1796427",
    "Europa-Park": "639738d3-9574-4f60-ab5b-4c392901320b",
    "Tokyo Disneyland": "3cc919f1-d16d-43e0-8c3f-1dd269bd1a42",
}

first, last = sys.argv[1], sys.argv[2]
print(f"{'park':27}{'days':>5}{'rides':>6}{'typical':>8}{'busy':>6}{'unknown':>9}")

for name, park_id in PARKS.items():
    response = get(f"/v1/entity/{park_id}/history/daily", {"from": first, "to": last})
    if not response.ok:
        print(f"{name:27}HTTP {response.status_code} {response.text[:200]}")
        continue
    body = response.json()
    if body["next"]:
        print(f"{name}: more pages exist, numbers are partial")

    open_days = set()
    rides = []  # (typical wait, busy wait) for rides with waits on most days
    unknown = operating = 0
    for entity in body["entities"]:
        if entity["entityType"] != "ATTRACTION":
            continue
        days = [d for d in entity["days"] if (d.get("standby") or {}).get("max")]
        open_days.update(d["date"] for d in days)
        unknown += sum(d.get("unknownMinutes") or 0 for d in days)
        operating += sum(d.get("operatingMinutes") or 0 for d in days)
        if len(days) >= 24:
            rides.append(
                (
                    statistics.median(d["standby"]["p50"] for d in days),
                    statistics.median(d["standby"]["p90"] for d in days),
                )
            )

    typical = statistics.median(r[0] for r in rides) if rides else 0
    busy = statistics.median(r[1] for r in rides) if rides else 0
    share = unknown / operating if operating else 0
    print(f"{name:27}{len(open_days):>5}{len(rides):>6}{typical:>8.0f}{busy:>6.0f}{share:>9.1%}")
