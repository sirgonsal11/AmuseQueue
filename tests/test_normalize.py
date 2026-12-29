import copy
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from amusequeue.normalize import normalize_live, rides_with_waits, to_slot

FIXTURES = Path(__file__).parent / "fixtures"
FETCHED_AT = datetime(2026, 12, 29, 0, 7, 42, tzinfo=UTC)


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def entity(response, name):
    return next(e for e in response["liveData"] if e["name"] == name)


def observe(response, name):
    ride_id = entity(response, name)["id"]
    return next(o for o in normalize_live(response, FETCHED_AT) if o.ride_id == ride_id)


def test_open_ride():
    observation = observe(load("live.json"), "Big Thunder Mountain Railroad")

    assert observation.status == "OPERATING"
    assert observation.wait_minutes == 80
    assert observation.slot_utc == datetime(2026, 12, 29, 0, 5, tzinfo=UTC)
    assert observation.source == "live"


def test_closed_ride():
    observation = observe(load("live.json"), "Pirate's Lair on Tom Sawyer Island")

    assert observation.status == "CLOSED"
    assert observation.wait_minutes is None


def test_down_ride():
    # A real Animal Kingdom response, saved while this ride was down.
    observation = observe(
        load("live_down.json"), "Expedition Everest - Legend of the Forbidden Mountain"
    )

    assert observation.status == "DOWN"
    assert observation.wait_minutes is None


@pytest.mark.parametrize(
    "name",
    [
        "Walt Disney's Enchanted Tiki Room",  # waitTime is null
        "The Disney Gallery",  # no queue at all
    ],
)
def test_operating_ride_without_a_wait(name):
    observation = observe(load("live.json"), name)

    assert observation.status == "OPERATING"
    assert observation.wait_minutes is None


def test_only_attractions_are_kept():
    response = load("live.json")
    expected = {e["id"] for e in response["liveData"] if e["entityType"] == "ATTRACTION"}

    observations = normalize_live(response, FETCHED_AT)

    assert {o.ride_id for o in observations} == expected
    assert len(observations) < len(response["liveData"])


# The cases below never showed up in a real response, so they edit a copy of one.
@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"status": "CLOSED"}, None),  # a leftover number on a closed ride
        ({"queue": {"STANDBY": {"waitTime": 301}}}, None),
        ({"queue": {"STANDBY": {"waitTime": 300}}}, 300),
        ({"queue": {"STANDBY": {"waitTime": 0}}}, 0),  # a real zero stays zero
        ({"queue": {"SINGLE_RIDER": {"waitTime": 10}}}, None),  # standby only
    ],
)
def test_edited_wait(changes, expected):
    response = copy.deepcopy(load("live.json"))
    entity(response, "Big Thunder Mountain Railroad").update(changes)

    assert observe(response, "Big Thunder Mountain Railroad").wait_minutes == expected


def test_rides_that_never_have_a_wait_are_left_out():
    pairs = [
        ("busy", 0), ("busy", 20),
        ("always-zero", 0), ("always-zero", 0),
        ("always-closed", None),
    ]

    assert rides_with_waits(pairs) == {"busy"}


def test_slot_needs_a_time_zone():
    with pytest.raises(ValueError):
        to_slot(datetime(2026, 12, 29, 0, 7))
