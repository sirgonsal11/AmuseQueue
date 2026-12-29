import json
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from amusequeue.config import load_settings
from amusequeue.dataset import Dataset
from amusequeue.registry import current_version, load_model, save_model, set_current
from amusequeue.storage import LocalStorage
from amusequeue.train import FEATURES, predict, train_model

SETTINGS = load_settings(
    {"PARK_ID": "park", "PARK_TIMEZONE": "America/Los_Angeles", "THEMEPARKS_API_KEY": "k"}
)
NOON = datetime(2026, 12, 28, 12, 0, 0, tzinfo=timezone.utc)


def made_up_table(seed, first_day, rows=2000):
    random = np.random.default_rng(seed)
    table = pd.DataFrame({name: random.integers(0, 60, rows) for name in FEATURES})
    table["ride_code"] = random.integers(0, 2, rows)
    table["target"] = table["wait_now"] + 20 * table["ride_code"] + random.normal(0, 3, rows)
    table["park_day"] = [first_day + timedelta(days=int(n)) for n in random.integers(0, 3, rows)]
    return table


DATA = Dataset(
    train=made_up_table(1, date(2026, 12, 1)),
    val=made_up_table(2, date(2026, 12, 4)),
    test=made_up_table(3, date(2026, 12, 7)),
    ride_codes={"ride-a": 0, "ride-b": 1},
)


@pytest.fixture(scope="module")
def model():
    return train_model(DATA.train, DATA.val)


@pytest.fixture
def storage(tmp_path):
    return LocalStorage(tmp_path)


def test_loaded_model_gives_identical_predictions(storage, model):
    version = save_model(storage, model, DATA, SETTINGS, scores={}, now=NOON)

    loaded, _ = load_model(storage, version)

    pd.testing.assert_series_equal(
        predict(loaded, DATA.test), predict(model, DATA.test), check_exact=True
    )


def test_meta_describes_the_model(storage, model):
    scores = {"lightgbm": {"15": 4.5}}

    version = save_model(storage, model, DATA, SETTINGS, scores, now=NOON)
    _, meta = load_model(storage, version)

    assert version == "20261228T120000Z"
    assert meta["features"] == FEATURES
    assert meta["ride_codes"] == {"ride-a": 0, "ride-b": 1}
    assert meta["park_id"] == "park"
    assert meta["data_dates"]["train"] == {"from": "2026-12-01", "to": "2026-12-03"}
    assert meta["data_dates"]["test"] == {"from": "2026-12-07", "to": "2026-12-09"}
    assert meta["train_end"] == "2026-12-06"
    assert meta["scores"] == scores
    assert meta["lightgbm_version"]


def test_saving_does_not_change_the_current_model(storage, model):
    assert current_version(storage) is None

    first = save_model(storage, model, DATA, SETTINGS, {}, now=NOON)
    assert current_version(storage) is None

    set_current(storage, first)
    save_model(storage, model, DATA, SETTINGS, {}, now=NOON + timedelta(seconds=1))

    assert current_version(storage) == first
    assert load_model(storage)[1]["version"] == first


def test_old_version_is_never_overwritten(storage, model):
    save_model(storage, model, DATA, SETTINGS, {"run": 1}, now=NOON)

    with pytest.raises(FileExistsError):
        save_model(storage, model, DATA, SETTINGS, {"run": 2}, now=NOON)

    assert load_model(storage, "20261228T120000Z")[1]["scores"] == {"run": 1}


def test_cannot_choose_a_version_that_is_not_saved(storage):
    with pytest.raises(KeyError):
        set_current(storage, "20260101T000000Z")

    assert current_version(storage) is None


def test_loading_with_no_current_model_fails(storage):
    with pytest.raises(KeyError):
        load_model(storage)


def test_model_with_other_features_is_refused(storage, model):
    version = save_model(storage, model, DATA, SETTINGS, {}, now=NOON)
    key = f"models/{version}/meta.json"
    meta = json.loads(storage.get_bytes(key))
    meta["features"].reverse()
    storage.put_bytes(key, json.dumps(meta).encode())

    with pytest.raises(ValueError, match="different features"):
        load_model(storage, version)
