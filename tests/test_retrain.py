import json
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from amusequeue import registry, retrain
from amusequeue.backfill import COLUMNS, save_samples
from amusequeue.config import load_settings
from amusequeue.storage import LocalStorage

SETTINGS = load_settings({
    "PARK_ID": "park", "PARK_TIMEZONE": "America/Los_Angeles", "THEMEPARKS_API_KEY": "k",
    "TRAIN_DAYS": "10", "VAL_DAYS": "2", "TEST_DAYS": "3",
})
NOW = datetime(2026, 12, 13, 20, 0, tzinfo=UTC)  # noon at the park


def history(wait_at_step, rides=("a", "b")):
    """Dec 1-12, 10 am to 6 pm at the park."""
    rows = []
    for day in range(1, 13):
        opening = datetime(2026, 12, day, 18, 0, tzinfo=UTC)
        for ride in rides:
            for step in range(96):
                slot = opening + timedelta(minutes=5 * step)
                rows.append((ride, slot, "OPERATING", wait_at_step(step), "backfill"))
    frame = pd.DataFrame(rows, columns=COLUMNS)
    return frame.astype({"slot_utc": "datetime64[us, UTC]", "wait_minutes": "Int16"})


def rising(step):
    return 5 + step  # easy to learn, and "no change" is always wrong


def flat(step):
    return 20  # "no change" is always right, so nothing can beat persistence


@pytest.fixture(autouse=True)
def no_api(monkeypatch):
    monkeypatch.setattr(retrain, "fetch_missing_history", lambda *args: None)


def storage_with(tmp_path, wait_at_step):
    storage = LocalStorage(tmp_path)
    save_samples(storage, history(wait_at_step))
    return storage


def run(storage, now=NOW):
    return retrain.retrain(SETTINGS, None, storage, now)


def make_current_old(storage, version):
    """Pretend a version was trained long ago, so comparing with it is fair."""
    key = registry.meta_key(version)
    meta = json.loads(storage.get_bytes(key))
    meta["train_end"] = "2026-11-01"
    storage.put_bytes(key, json.dumps(meta).encode())


def test_first_model_is_promoted_if_it_beats_persistence(tmp_path):
    storage = storage_with(tmp_path, rising)

    record = run(storage)

    assert record["promoted"]
    assert record["previous_version"] is None
    assert registry.current_version(storage) == record["version"]
    saved = json.loads(storage.get_bytes(f"logs/retrain/{record['version']}.json"))
    assert saved == record
    assert set(record["scores"]) == {"candidate", "persistence", "historical"}


def test_first_model_is_rejected_if_persistence_wins(tmp_path):
    storage = storage_with(tmp_path, flat)

    record = run(storage)

    assert not record["promoted"]
    assert registry.current_version(storage) is None
    assert storage.exists(f"logs/retrain/{record['version']}.json")


def test_rejected_if_not_better_than_the_current_model(tmp_path):
    storage = storage_with(tmp_path, rising)
    first = run(storage)["version"]
    make_current_old(storage, first)

    # The same data gives the same model, so it is not an improvement.
    record = run(storage, NOW + timedelta(seconds=1))

    assert not record["promoted"]
    assert record["scores"]["current"] == record["scores"]["candidate"]
    assert registry.current_version(storage) == first


def test_promoted_if_better_than_the_current_model(tmp_path):
    storage = storage_with(tmp_path, flat)
    run(storage)  # saves a model that predicts no change
    old = json.loads(storage.get_bytes(storage.list_keys("logs/")[0]))["version"]
    registry.set_current(storage, old)
    make_current_old(storage, old)
    save_samples(storage, history(rising))  # the waits now behave differently

    record = run(storage, NOW + timedelta(seconds=1))

    assert record["promoted"]
    assert record["previous_version"] == old
    assert registry.current_version(storage) == record["version"]


def test_unfair_comparison_keeps_the_current_model(tmp_path):
    storage = storage_with(tmp_path, rising)
    first = run(storage)["version"]

    # Its validation days are now among the test days.
    record = run(storage, NOW - timedelta(days=1))

    assert not record["promoted"]
    assert "Unfair" in record["reason"]
    assert registry.current_version(storage) == first


@pytest.mark.parametrize("broken", ["training", "saving the log"])
def test_a_crash_leaves_the_current_model(tmp_path, monkeypatch, broken):
    storage = storage_with(tmp_path, rising)
    registry_version = run(storage)["version"]
    make_current_old(storage, registry_version)
    before = storage.get_bytes(registry.CURRENT_KEY)
    # Force a promotion, so that only the crash can stop it.
    monkeypatch.setattr(retrain, "decide", lambda *args: (True, "forced"))

    def crash(*args, **kwargs):
        raise OSError("simulated crash")

    if broken == "training":
        monkeypatch.setattr(retrain, "train_model", crash)
    else:
        original = storage.put_bytes
        monkeypatch.setattr(
            storage, "put_bytes",
            lambda key, data: crash() if key.startswith("logs/") else original(key, data),
        )

    with pytest.raises(OSError, match="simulated crash"):
        run(storage, NOW + timedelta(seconds=1))

    assert storage.get_bytes(registry.CURRENT_KEY) == before


def test_current_model_is_scored_even_with_a_new_ride(tmp_path):
    storage = storage_with(tmp_path, rising)
    make_current_old(storage, run(storage)["version"])
    save_samples(storage, history(rising, rides=("0-new",)))  # takes code 0

    record = run(storage, NOW + timedelta(seconds=1))

    assert "current" in record["scores"]


def test_cleaning_prefers_live_and_leaves_out_today(tmp_path):
    storage = LocalStorage(tmp_path)
    save_samples(storage, history(flat, rides=("a",)))

    def snapshot(key, wait):
        ride = {"id": "a", "entityType": "ATTRACTION", "status": "OPERATING",
                "queue": {"STANDBY": {"waitTime": wait}}}
        storage.put_bytes(key, json.dumps({"liveData": [ride]}).encode())

    snapshot("raw/live/date=2026-12-12/180012.json", 45)
    snapshot("raw/live/date=2026-12-13/190000.json", 60)  # today

    rows = retrain.clean(storage, SETTINGS, date(2026, 12, 13))

    at = rows.set_index("slot_utc").loc[datetime(2026, 12, 12, 18, 0, tzinfo=UTC)]
    assert (at["wait_minutes"], at["source"]) == (45, "live")
    assert rows["slot_utc"].max() < datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
    assert storage.exists("observations/date=2026-12-12.parquet")
    # Dec 12 ran past midnight UTC, so its evening is in the next date's file.
    assert storage.exists("observations/date=2026-12-13.parquet")


@pytest.mark.parametrize("saved_days, asked", [((), 10), (range(3, 13), 7), (range(3, 9), 7),
                                               (range(5, 13), 10)])
def test_history_is_fetched_back_to_the_oldest_missing_day(tmp_path, monkeypatch,
                                                           saved_days, asked):
    monkeypatch.undo()  # use the real fetch_missing_history
    storage = LocalStorage(tmp_path)
    frame = history(flat, rides=("a",))
    frame = frame[frame["slot_utc"].dt.day.isin(saved_days)]
    if not frame.empty:
        save_samples(storage, frame)
    calls = []
    monkeypatch.setattr(
        retrain, "backfill",
        lambda settings, api, store, today: calls.append(settings.train_days),
    )

    retrain.fetch_missing_history(SETTINGS, None, storage, date(2026, 12, 13))

    assert calls == [asked]
