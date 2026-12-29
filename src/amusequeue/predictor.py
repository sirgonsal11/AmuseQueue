"""Load the current model and make predictions from recent snapshots."""

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pandas as pd

from amusequeue import registry
from amusequeue.collector import snapshot_time
from amusequeue.config import Settings
from amusequeue.features import FEATURE_NAMES, LAGS, build_features, index_observations
from amusequeue.normalize import normalize_live
from amusequeue.train import predict

# The longest lag, how stale its value may be, and one spare slot: 75 minutes.
SPARE_MINUTES = 5

log = logging.getLogger(__name__)


class PredictionError(Exception):
    """There is no prediction to give. The message says why."""


class NoModel(PredictionError):
    pass


class StaleData(PredictionError):
    pass


class UnknownRide(PredictionError):
    pass


class BadHorizon(PredictionError):
    pass


class RideClosed(PredictionError):
    pass


@dataclass(frozen=True)
class Prediction:
    ride_id: str
    minutes_ahead: int
    predicted_wait: float
    current_wait: int
    as_of: datetime
    model_version: str


class Predictor:
    """Keeps one model in memory and replaces it when current.json changes."""

    def __init__(self, storage, settings: Settings, clock=time.monotonic):
        self.storage = storage
        self.settings = settings
        self.clock = clock
        self._loaded = None  # (model, meta), replaced in one step
        self._checked_at = None
        self._lock = threading.Lock()  # so two requests do not both reload
        self.refresh()

    def refresh(self) -> None:
        """Load the current model if it changed. On failure, keep the old one."""
        with self._lock:
            now = self.clock()
            # With no model yet, look every time, so the first one is used at once.
            if (self._loaded is not None
                    and now - self._checked_at < self.settings.model_check_seconds):
                return
            self._checked_at = now
            try:
                version = registry.current_version(self.storage)
                loaded_version = self._loaded[1]["version"] if self._loaded else None
                if version is not None and version != loaded_version:
                    self._loaded = registry.load_model(self.storage, version)
                    log.info("Loaded model %s", version)
            except Exception:
                log.exception("Could not load the current model")

    @property
    def model_version(self) -> str | None:
        return self._loaded[1]["version"] if self._loaded else None

    @property
    def ride_ids(self) -> list[str]:
        """The rides the current model can forecast."""
        return list(self._loaded[1]["ride_codes"]) if self._loaded else []

    def recent_observations(self, now: datetime) -> tuple[list, datetime | None]:
        """Observations from the last 75 minutes, and when the newest was fetched."""
        window = max(LAGS) + self.settings.max_stale_minutes + SPARE_MINUTES
        start = now.astimezone(UTC) - timedelta(minutes=window)
        # The window can cross midnight UTC, so it may span two folders.
        keys = [
            key
            for day in sorted({start.date(), now.astimezone(UTC).date()})
            for key in self.storage.list_keys(f"raw/live/date={day:%Y-%m-%d}/")
            if start <= snapshot_time(key) <= now
        ]
        observations = []
        for key in keys:
            response = json.loads(self.storage.get_bytes(key))
            observations += normalize_live(response, snapshot_time(key))
        return observations, snapshot_time(keys[-1]) if keys else None

    def predict(self, ride_id: str, minutes_ahead: int, now: datetime | None = None) -> Prediction:
        """Forecast one ride, using only what was known at now."""
        now = now or datetime.now(UTC)
        self.refresh()
        if self._loaded is None:
            raise NoModel("There is no model yet. Run the retraining job.")
        model, meta = self._loaded
        if minutes_ahead not in self.settings.horizons:
            choices = ", ".join(map(str, self.settings.horizons))
            raise BadHorizon(f"minutes_ahead must be one of {choices}")
        if ride_id not in meta["ride_codes"]:
            raise UnknownRide("The model does not know this ride")

        observations, fetched_at = self.recent_observations(now)
        max_stale = timedelta(minutes=self.settings.max_stale_minutes)
        if not observations or now - fetched_at > max_stale:
            raise StaleData("There is no recent wait time data. Is the collector running?")

        slot = max(o.slot_utc for o in observations)
        features = build_features(
            index_observations(observations),
            ride_id,
            slot,
            minutes_ahead,
            ride_codes=meta["ride_codes"],
            timezone=meta["park_timezone"],
            max_stale_minutes=self.settings.max_stale_minutes,
        )
        row = pd.DataFrame([features], columns=list(FEATURE_NAMES))
        current_wait = row["wait_now"].iloc[0]
        if math.isnan(current_wait):
            raise RideClosed("This ride has no wait time right now. It may be closed.")
        return Prediction(
            ride_id=ride_id,
            minutes_ahead=minutes_ahead,
            predicted_wait=float(predict(model, row).iloc[0]),  # never below 0
            current_wait=int(current_wait),
            as_of=slot,
            model_version=meta["version"],
        )
