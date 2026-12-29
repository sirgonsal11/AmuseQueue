import json
from datetime import UTC, date, datetime, timedelta

import pytest

from amusequeue import predictor, registry
from amusequeue.collector import snapshot_key
from amusequeue.config import load_settings
from amusequeue.dataset import Dataset, build_table
from amusequeue.features import FEATURE_NAMES, index_observations
from amusequeue.retrain import live_observations
from amusequeue.storage import LocalStorage
from amusequeue.train import predict, train_model

SETTINGS = load_settings(
    {"PARK_ID": "park", "PARK_TIMEZONE": "America/Los_Angeles", "THEMEPARKS_API_KEY": "k"}
)
CODES = {"a": 0, "b": 1}
# 2 pm to 6 pm at the park on Dec 12, which crosses midnight UTC.
START = datetime(2026, 12, 12, 22, 0, 30, tzinfo=UTC)
NOW = START + timedelta(hours=3, minutes=1)


def save_snapshot(storage, fetched_at, waits):
    """waits is {ride_id: minutes, or None for a closed ride}."""
    rides = [
        {"id": ride, "entityType": "ATTRACTION",
         "status": "CLOSED" if wait is None else "OPERATING",
         "queue": {"STANDBY": {"waitTime": wait}}}
        for ride, wait in waits.items()
    ]
    storage.put_bytes(snapshot_key(fetched_at), json.dumps({"liveData": rides}).encode())


@pytest.fixture
def storage(tmp_path):
    storage = LocalStorage(tmp_path)
    for step in range(48):
        if step == 30:
            continue  # a gap, so that one lag has to use an older value
        save_snapshot(storage, START + timedelta(minutes=5 * step), {"a": 10 + step, "b": 60})
    return storage


def training_table(storage):
    """The rows training would build from the same snapshots."""
    observations = live_observations(storage, date(2026, 12, 12), START + timedelta(days=1))
    index = index_observations(observations.itertuples())
    return build_table(index, CODES, {date(2026, 12, 12)}, SETTINGS)


def save_current_model(storage):
    table = training_table(storage)
    model = train_model(table, table)
    data = Dataset(train=table, val=table, test=table, ride_codes=CODES)
    version = registry.save_model(storage, model, data, SETTINGS, {})
    registry.set_current(storage, version)
    return model, version


def test_features_for_a_past_moment_match_the_training_row(storage, monkeypatch):
    save_current_model(storage)
    table = training_table(storage)
    service = predictor.Predictor(storage, SETTINGS)
    seen = []
    monkeypatch.setattr(
        predictor, "predict", lambda model, row: seen.append(row) or row["wait_now"]
    )

    # Later snapshots exist, so this also checks that the future is ignored.
    rows = table[table["slot_utc"] >= START + timedelta(hours=1)]
    for expected in rows.iloc[::7].itertuples():
        seen.clear()
        service.predict(
            expected.ride_id, expected.minutes_ahead, expected.slot_utc + timedelta(minutes=1)
        )
        actual = seen[0].iloc[0].tolist()
        assert actual == pytest.approx(
            [getattr(expected, name) for name in FEATURE_NAMES], abs=0, nan_ok=True
        )


def test_prediction(storage):
    model, version = save_current_model(storage)
    table = training_table(storage)
    slot = START.replace(second=0) + timedelta(hours=2)

    result = predictor.Predictor(storage, SETTINGS).predict("a", 15, slot + timedelta(minutes=1))

    row = table[(table["ride_id"] == "a") & (table["slot_utc"] == slot)
                & (table["minutes_ahead"] == 15)]
    assert result.predicted_wait == predict(model, row).iloc[0]
    assert (result.current_wait, result.as_of, result.model_version) == (34, slot, version)


def test_no_model(storage):
    with pytest.raises(predictor.NoModel):
        predictor.Predictor(storage, SETTINGS).predict("a", 15, NOW)


@pytest.mark.parametrize("ride, minutes, error", [
    ("nope", 15, predictor.UnknownRide),
    ("a", 20, predictor.BadHorizon),
])
def test_bad_request(storage, ride, minutes, error):
    save_current_model(storage)

    with pytest.raises(error):
        predictor.Predictor(storage, SETTINGS).predict(ride, minutes, START + timedelta(hours=2))


def test_old_snapshots_are_stale(storage):
    save_current_model(storage)
    last = START + timedelta(minutes=5 * 47)
    service = predictor.Predictor(storage, SETTINGS)

    service.predict("a", 15, last + timedelta(minutes=10))
    with pytest.raises(predictor.StaleData):
        service.predict("a", 15, last + timedelta(minutes=11))


def test_closed_ride(storage):
    save_current_model(storage)
    closed_at = START + timedelta(minutes=5 * 48)
    save_snapshot(storage, closed_at, {"a": None, "b": 60})

    with pytest.raises(predictor.RideClosed):
        predictor.Predictor(storage, SETTINGS).predict("a", 15, closed_at)


def test_reloads_only_after_the_check_interval(storage):
    _, first = save_current_model(storage)
    clock = [0.0]
    service = predictor.Predictor(storage, SETTINGS, clock=lambda: clock[0])
    model, meta = registry.load_model(storage)
    table = training_table(storage)
    data = Dataset(train=table, val=table, test=table, ride_codes=CODES)
    second = registry.save_model(
        storage, model, data, SETTINGS, {}, now=datetime(2030, 1, 1, tzinfo=UTC)
    )
    registry.set_current(storage, second)
    at = START + timedelta(hours=2)

    clock[0] = 299
    assert service.predict("a", 15, at).model_version == first
    clock[0] = 300
    assert service.predict("a", 15, at).model_version == second


def test_failed_reload_keeps_the_old_model(storage):
    _, first = save_current_model(storage)
    clock = [0.0]
    service = predictor.Predictor(storage, SETTINGS, clock=lambda: clock[0])
    storage.put_bytes(registry.CURRENT_KEY, b"not json")

    clock[0] = 300

    assert service.predict("a", 15, START + timedelta(hours=2)).model_version == first
