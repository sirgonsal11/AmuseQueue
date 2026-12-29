"""Save and load model versions.

Each version is a folder, models/<version>/, holding model.txt (the trees) and
meta.json (what is needed to use them). models/current.json names the version
in use. Old versions are never overwritten.
"""

import json
from datetime import datetime, timezone

import lightgbm as lgb

from amusequeue.config import Settings
from amusequeue.dataset import Dataset
from amusequeue.features import FEATURE_NAMES

CURRENT_KEY = "models/current.json"


def model_key(version: str) -> str:
    return f"models/{version}/model.txt"


def meta_key(version: str) -> str:
    return f"models/{version}/meta.json"


def save_model(
    storage,
    model: lgb.Booster,
    data: Dataset,
    settings: Settings,
    scores: dict,
    now: datetime | None = None,
) -> str:
    """Save a new version and return its name. This does not make it current.

    data is the Dataset the model was trained and scored on. scores is any
    dictionary that can be written as JSON.
    """
    now = now or datetime.now(timezone.utc)
    version = now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if storage.exists(model_key(version)):
        raise FileExistsError(f"Model version {version} already exists")

    dates = {
        name: {
            "from": table["park_day"].min().isoformat(),
            "to": table["park_day"].max().isoformat(),
        }
        for name, table in (("train", data.train), ("val", data.val), ("test", data.test))
    }
    meta = {
        "version": version,
        "features": list(FEATURE_NAMES),
        "ride_codes": data.ride_codes,
        "park_id": settings.park_id,
        "park_timezone": settings.park_timezone,
        "data_dates": dates,
        # The last park day that shaped the model. Validation days count,
        # because they decide how many trees are kept.
        "train_end": dates["val"]["to"],
        "scores": scores,
        "lightgbm_version": lgb.__version__,
    }
    meta_bytes = json.dumps(meta, indent=2).encode()

    # model_to_string keeps only the best trees, the ones predict() uses.
    storage.put_bytes(model_key(version), model.model_to_string().encode())
    # meta.json goes last, so a version that has it is complete.
    storage.put_bytes(meta_key(version), meta_bytes)
    return version


def set_current(storage, version: str) -> None:
    """Make a saved version the one in use."""
    for key in (model_key(version), meta_key(version)):
        if not storage.exists(key):
            raise KeyError(key)
    storage.put_bytes(CURRENT_KEY, json.dumps({"version": version}).encode())


def current_version(storage) -> str | None:
    """The version in use, or None if no model has been chosen yet."""
    if not storage.exists(CURRENT_KEY):
        return None
    return json.loads(storage.get_bytes(CURRENT_KEY))["version"]


def load_model(storage, version: str | None = None) -> tuple[lgb.Booster, dict]:
    """Return (model, meta) for a version, or for the current one."""
    version = version or current_version(storage)
    if version is None:
        raise KeyError(CURRENT_KEY)
    meta = json.loads(storage.get_bytes(meta_key(version)))
    # A model trained on other features would give wrong answers without an error.
    if meta["features"] != list(FEATURE_NAMES):
        raise ValueError(f"Model {version} was trained with different features")
    model = lgb.Booster(model_str=storage.get_bytes(model_key(version)).decode())
    return model, meta
